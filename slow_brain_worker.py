from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Optional dependencies. The worker degrades gracefully if some are missing.
try:
    import torch
except Exception:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]

try:
    from PIL import Image
except Exception:  # pragma: no cover - optional dependency
    Image = None  # type: ignore[assignment]

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - optional dependency
    SentenceTransformer = None  # type: ignore[assignment]

try:
    from faster_whisper import WhisperModel
except Exception:  # pragma: no cover - optional dependency
    WhisperModel = None  # type: ignore[assignment]

try:
    import whisper as openai_whisper
except Exception:  # pragma: no cover - optional dependency
    openai_whisper = None  # type: ignore[assignment]

try:
    from transformers import AutoModel, AutoProcessor
except Exception:  # pragma: no cover - optional dependency
    AutoModel = None  # type: ignore[assignment]
    AutoProcessor = None  # type: ignore[assignment]


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("slow_brain_worker")


CATEGORY_DESCRIPTIONS: dict[str, list[str]] = {
    "anxiety_indicators": [
        "a worried or frustrated customer in a retail store",
        "a tense but non-violent retail interaction with anxiety or confusion",
        "a customer showing stress, hesitation, or concern at a service counter",
    ],
    "verbal_aggression": [
        "a customer yelling aggressively at a retail employee",
        "an angry verbal argument in a store",
        "a person shouting at staff at a checkout or service desk",
    ],
    "posturing_intimidation": [
        "a threatening or intimidating posture toward a store employee",
        "a customer leaning in aggressively and invading personal space",
        "an intimidating face to face confrontation in a retail store",
    ],
    "physical_escalation": [
        "a physical confrontation or violent escalation in a store",
        "someone throwing objects or striking surfaces in a retail environment",
        "physical aggression toward retail staff",
    ],
    "crowding_environmental": [
        "multiple customers crowding around an employee in a store",
        "a chaotic crowd forming around a tense retail incident",
        "group movement and crowding near a retail counter",
    ],
}

CATEGORY_ORDER: list[str] = list(CATEGORY_DESCRIPTIONS.keys())

TRANSCRIPT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "anxiety_indicators": (
        "worried", "confused", "frustrated", "upset", "nervous", "please", "policy", "return",
        "refund", "manager", "help", "calm down", "listen", "sorry",
    ),
    "verbal_aggression": (
        "yell", "shout", "scream", "idiot", "stupid", "hate", "damn", "hell", "fuck", "bullshit",
        "this is ridiculous", "you people", "do your job", "i'm not leaving", "i said",
    ),
    "posturing_intimidation": (
        "come here", "look at me", "say that again", "you better", "back up", "don't test me",
        "step outside", "i'm warning you", "i'll be waiting", "try me",
    ),
    "physical_escalation": (
        "hit", "throw", "punch", "fight", "grab", "touch me", "don't touch me", "break", "smash",
        "move", "get off", "security", "call the police",
    ),
    "crowding_environmental": (
        "everyone", "people", "crowd", "group", "all of y'all", "all of you", "back up everybody",
        "what's going on", "record this", "they're over here",
    ),
}


@dataclass(slots=True)
class SlowBrainConfig:
    processing_root: str = "./processing_node_output/events"
    event_dir: Optional[str] = None
    recursive_scan: bool = False
    require_finalized: bool = True
    overwrite_existing: bool = True

    num_video_frames: int = 12
    min_video_frames: int = 4
    frame_resize_width: int = 224
    frame_resize_height: int = 224

    transcription_backend_preference: tuple[str, ...] = ("faster_whisper", "whisper")
    faster_whisper_model_size: str = "small"
    faster_whisper_compute_type: str = "int8"
    whisper_model_size: str = "base"

    use_xclip_first: bool = True
    xclip_model_name: str = "microsoft/xclip-base-patch32"
    clip_model_name: str = "openai/clip-vit-base-patch32"

    text_embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    fallback_text_embedding_dim: int = 384

    transcript_weight: float = 0.50
    visual_weight: float = 0.35
    audio_weight: float = 0.15

    save_debug_frames: bool = False
    debug_dir_name: str = "slow_brain_debug"
    output_filename: str = "slow_brain_output.json"


@dataclass(slots=True)
class AudioFeatures:
    duration_seconds: float = 0.0
    sample_rate: int = 16000
    channels: int = 1
    rms: float = 0.0
    peak: float = 0.0
    zero_crossing_rate: float = 0.0


@dataclass(slots=True)
class VideoAnalysisResult:
    backend: str
    category_scores: dict[str, float]
    video_embedding: list[float]
    num_sampled_frames: int


@dataclass(slots=True)
class TranscriptResult:
    backend: str
    text: str
    segments: list[dict] = field(default_factory=list)


class TextEmbedder:
    def __init__(self, config: SlowBrainConfig) -> None:
        self.config = config
        self.backend = "hashed_fallback"
        self.model = None
        self.embedding_dim = config.fallback_text_embedding_dim

        if SentenceTransformer is not None:
            try:
                self.model = SentenceTransformer(config.text_embedding_model_name)
                # Try to infer embedding dimension.
                probe = self.model.encode(["probe"], normalize_embeddings=True)
                if len(probe.shape) == 2 and probe.shape[1] > 0:
                    self.embedding_dim = int(probe.shape[1])
                self.backend = f"sentence_transformers:{config.text_embedding_model_name}"
                logger.info("Loaded text embedder backend=%s", self.backend)
            except Exception:
                logger.exception("Failed to load SentenceTransformer model. Falling back to hashed embeddings.")
                self.model = None

    def encode(self, text: str) -> list[float]:
        text = (text or "").strip()
        if self.model is not None:
            try:
                vector = self.model.encode([text], normalize_embeddings=True)[0]
                return [float(x) for x in np.asarray(vector, dtype=np.float32)]
            except Exception:
                logger.exception("SentenceTransformer encoding failed. Falling back to hashed embedding.")

        return self._hashed_embedding(text, self.embedding_dim)

    @staticmethod
    def _hashed_embedding(text: str, dim: int) -> list[float]:
        vec = np.zeros(dim, dtype=np.float32)
        if not text:
            return vec.tolist()

        tokens = re.findall(r"[a-zA-Z0-9_']+", text.lower())
        if not tokens:
            return vec.tolist()

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], byteorder="big", signed=False) % dim
            sign = -1.0 if (digest[4] % 2) else 1.0
            weight = 1.0 + (digest[5] / 255.0)
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()


class Transcriber:
    def __init__(self, config: SlowBrainConfig) -> None:
        self.config = config
        self.backend = "none"
        self.model = None
        self._load_backend()

    def _load_backend(self) -> None:
        for backend in self.config.transcription_backend_preference:
            if backend == "faster_whisper" and WhisperModel is not None:
                try:
                    device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
                    self.model = WhisperModel(
                        self.config.faster_whisper_model_size,
                        device=device,
                        compute_type=self.config.faster_whisper_compute_type,
                    )
                    self.backend = f"faster_whisper:{self.config.faster_whisper_model_size}"
                    logger.info("Loaded transcription backend=%s", self.backend)
                    return
                except Exception:
                    logger.exception("Failed to load faster-whisper backend.")
            elif backend == "whisper" and openai_whisper is not None:
                try:
                    self.model = openai_whisper.load_model(self.config.whisper_model_size)
                    self.backend = f"whisper:{self.config.whisper_model_size}"
                    logger.info("Loaded transcription backend=%s", self.backend)
                    return
                except Exception:
                    logger.exception("Failed to load Whisper backend.")

        logger.warning("No transcription backend available. Transcript output will be empty.")

    def transcribe(self, audio_path: Path) -> TranscriptResult:
        if not audio_path.exists():
            return TranscriptResult(backend="missing_audio", text="", segments=[])

        if self.backend.startswith("faster_whisper") and self.model is not None:
            try:
                segments, info = self.model.transcribe(str(audio_path))
                result_segments: list[dict] = []
                texts: list[str] = []
                for segment in segments:
                    seg_text = (segment.text or "").strip()
                    if seg_text:
                        texts.append(seg_text)
                    result_segments.append(
                        {
                            "start": float(getattr(segment, "start", 0.0)),
                            "end": float(getattr(segment, "end", 0.0)),
                            "text": seg_text,
                        }
                    )
                return TranscriptResult(
                    backend=self.backend,
                    text=" ".join(texts).strip(),
                    segments=result_segments,
                )
            except Exception:
                logger.exception("faster-whisper transcription failed for %s", audio_path)

        if self.backend.startswith("whisper") and self.model is not None:
            try:
                result = self.model.transcribe(str(audio_path))
                segments = result.get("segments", []) if isinstance(result, dict) else []
                norm_segments = []
                for segment in segments:
                    norm_segments.append(
                        {
                            "start": float(segment.get("start", 0.0)),
                            "end": float(segment.get("end", 0.0)),
                            "text": str(segment.get("text", "")).strip(),
                        }
                    )
                return TranscriptResult(
                    backend=self.backend,
                    text=str(result.get("text", "")).strip() if isinstance(result, dict) else "",
                    segments=norm_segments,
                )
            except Exception:
                logger.exception("Whisper transcription failed for %s", audio_path)

        return TranscriptResult(backend="none", text="", segments=[])


class VideoScorer:
    def __init__(self, config: SlowBrainConfig) -> None:
        self.config = config
        self.device = "cpu"
        if torch is not None and torch.cuda.is_available():
            self.device = "cuda"

        self.backend = "none"
        self.processor = None
        self.model = None
        self.embedding_dim = 0

        self._load_backend()

    def _load_backend(self) -> None:
        if AutoProcessor is None or AutoModel is None or torch is None or Image is None:
            logger.warning("Transformers, torch, or PIL are unavailable. Video scoring will use heuristic fallback.")
            return

        if self.config.use_xclip_first:
            try:
                self.processor = AutoProcessor.from_pretrained(self.config.xclip_model_name)
                self.model = AutoModel.from_pretrained(self.config.xclip_model_name)
                self.model.to(self.device)
                self.model.eval()
                self.backend = f"xclip:{self.config.xclip_model_name}"
                self.embedding_dim = int(getattr(self.model.config, "projection_dim", 512))
                logger.info("Loaded video backend=%s", self.backend)
                return
            except Exception:
                logger.exception("Failed loading X-CLIP backend. Falling back to CLIP.")
                self.processor = None
                self.model = None

        try:
            self.processor = AutoProcessor.from_pretrained(self.config.clip_model_name)
            self.model = AutoModel.from_pretrained(self.config.clip_model_name)
            self.model.to(self.device)
            self.model.eval()
            self.backend = f"clip:{self.config.clip_model_name}"
            self.embedding_dim = int(getattr(self.model.config, "projection_dim", 512))
            logger.info("Loaded video backend=%s", self.backend)
        except Exception:
            logger.exception("Failed loading CLIP backend. Video scoring will use heuristic fallback.")
            self.processor = None
            self.model = None
            self.backend = "none"

    def score(self, frames_rgb: list[np.ndarray]) -> VideoAnalysisResult:
        if not frames_rgb:
            return VideoAnalysisResult(
                backend="no_frames",
                category_scores={category: 0.0 for category in CATEGORY_ORDER},
                video_embedding=[],
                num_sampled_frames=0,
            )

        if self.backend.startswith("xclip"):
            try:
                return self._score_with_xclip(frames_rgb)
            except Exception:
                logger.exception("X-CLIP scoring failed. Falling back.")

        if self.backend.startswith("clip"):
            try:
                return self._score_with_clip(frames_rgb)
            except Exception:
                logger.exception("CLIP scoring failed. Falling back.")

        return self._heuristic_fallback(frames_rgb)

    def _score_with_xclip(self, frames_rgb: list[np.ndarray]) -> VideoAnalysisResult:
        assert self.processor is not None and self.model is not None and torch is not None

        prompts, mapping = self._flatten_prompts()
        inputs = self.processor(
            text=prompts,
            videos=frames_rgb,
            return_tensors="pt",
            padding=True,
        )
        inputs = {key: value.to(self.device) if hasattr(value, "to") else value for key, value in inputs.items()}

        with torch.inference_mode():
            outputs = self.model(**inputs)
            logits = outputs.logits_per_video[0]
            probs = torch.softmax(logits, dim=0).detach().cpu().numpy()
            video_embeds = outputs.video_embeds[0].detach().cpu().numpy().astype(np.float32)

        cat_scores = self._collapse_prompt_scores(probs.tolist(), mapping)
        video_embeds /= np.linalg.norm(video_embeds) + 1e-8

        return VideoAnalysisResult(
            backend=self.backend,
            category_scores=cat_scores,
            video_embedding=[float(x) for x in video_embeds],
            num_sampled_frames=len(frames_rgb),
        )

    def _score_with_clip(self, frames_rgb: list[np.ndarray]) -> VideoAnalysisResult:
        assert self.processor is not None and self.model is not None and torch is not None and Image is not None

        prompts, mapping = self._flatten_prompts()
        pil_frames = [Image.fromarray(frame) for frame in frames_rgb]

        text_inputs = self.processor(text=prompts, return_tensors="pt", padding=True)
        image_inputs = self.processor(images=pil_frames, return_tensors="pt", padding=True)
        text_inputs = {key: value.to(self.device) if hasattr(value, "to") else value for key, value in text_inputs.items()}
        image_inputs = {key: value.to(self.device) if hasattr(value, "to") else value for key, value in image_inputs.items()}

        with torch.inference_mode():
            text_features = self.model.get_text_features(**text_inputs)
            image_features = self.model.get_image_features(**image_inputs)
            text_features = torch.nn.functional.normalize(text_features, dim=-1)
            image_features = torch.nn.functional.normalize(image_features, dim=-1)
            similarity = image_features @ text_features.T
            probs = torch.softmax(similarity, dim=-1).mean(dim=0).detach().cpu().numpy()
            video_embed = image_features.mean(dim=0)
            video_embed = torch.nn.functional.normalize(video_embed, dim=0).detach().cpu().numpy().astype(np.float32)

        cat_scores = self._collapse_prompt_scores(probs.tolist(), mapping)
        return VideoAnalysisResult(
            backend=self.backend,
            category_scores=cat_scores,
            video_embedding=[float(x) for x in video_embed],
            num_sampled_frames=len(frames_rgb),
        )

    def _heuristic_fallback(self, frames_rgb: list[np.ndarray]) -> VideoAnalysisResult:
        motion = self._compute_motion_intensity(frames_rgb)
        brightness = float(np.mean([np.mean(frame) for frame in frames_rgb])) / 255.0

        scores = {
            "anxiety_indicators": 0.35 + 0.10 * (1.0 - motion),
            "verbal_aggression": 0.30 + 0.15 * motion,
            "posturing_intimidation": 0.25 + 0.20 * motion,
            "physical_escalation": 0.15 + 0.40 * motion,
            "crowding_environmental": 0.20 + 0.15 * motion + 0.05 * brightness,
        }
        scores = normalize_scores(scores)

        frame_means = np.array([np.mean(frame, axis=(0, 1)) for frame in frames_rgb], dtype=np.float32)
        embed = frame_means.mean(axis=0)
        if embed.ndim == 0:
            embed = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        embed = np.tile(embed / 255.0, 128)[:384]
        embed = embed.astype(np.float32)
        norm = float(np.linalg.norm(embed))
        if norm > 0:
            embed /= norm

        return VideoAnalysisResult(
            backend="heuristic_fallback",
            category_scores=scores,
            video_embedding=[float(x) for x in embed],
            num_sampled_frames=len(frames_rgb),
        )

    def _flatten_prompts(self) -> tuple[list[str], list[str]]:
        prompts: list[str] = []
        mapping: list[str] = []
        for category, prompt_list in CATEGORY_DESCRIPTIONS.items():
            for prompt in prompt_list:
                prompts.append(prompt)
                mapping.append(category)
        return prompts, mapping

    @staticmethod
    def _collapse_prompt_scores(prompt_scores: list[float], mapping: list[str]) -> dict[str, float]:
        grouped: dict[str, list[float]] = {category: [] for category in CATEGORY_ORDER}
        for score, category in zip(prompt_scores, mapping, strict=False):
            grouped[category].append(float(score))
        collapsed = {
            category: (sum(values) / len(values) if values else 0.0)
            for category, values in grouped.items()
        }
        return normalize_scores(collapsed)

    @staticmethod
    def _compute_motion_intensity(frames_rgb: list[np.ndarray]) -> float:
        if len(frames_rgb) < 2:
            return 0.0

        diffs: list[float] = []
        prev = cv2.cvtColor(frames_rgb[0], cv2.COLOR_RGB2GRAY)
        for frame in frames_rgb[1:]:
            cur = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            diff = cv2.absdiff(prev, cur)
            diffs.append(float(np.mean(diff)) / 255.0)
            prev = cur
        return float(np.clip(np.mean(diffs), 0.0, 1.0)) if diffs else 0.0


class SlowBrainWorker:
    def __init__(self, config: SlowBrainConfig) -> None:
        self.config = config
        self.transcriber = Transcriber(config)
        self.video_scorer = VideoScorer(config)
        self.text_embedder = TextEmbedder(config)

    def run(self) -> int:
        event_dirs = self._discover_event_dirs()
        if not event_dirs:
            logger.error("No event directories found to process.")
            return 1

        processed = 0
        failed = 0
        for event_dir in event_dirs:
            try:
                self.process_event_dir(event_dir)
                processed += 1
            except Exception:
                logger.exception("Failed processing event directory %s", event_dir)
                failed += 1

        logger.info("Slow Brain complete. processed=%d failed=%d", processed, failed)
        return 0 if failed == 0 else 2

    def process_event_dir(self, event_dir: Path) -> Path:
        event_dir = event_dir.resolve()
        manifest = self._load_json(event_dir / "manifest.json")
        session_meta = self._load_json(event_dir / "session_metadata.json")

        if self.config.require_finalized and not bool(manifest.get("finalized", False)):
            raise RuntimeError(f"Event is not finalized yet: {event_dir}")

        output_path = event_dir / self.config.output_filename
        if output_path.exists() and not self.config.overwrite_existing:
            logger.info("Skipping already processed event_dir=%s", event_dir)
            return output_path

        assembled_dir = event_dir / "assembled"
        audio_path = assembled_dir / "incident_audio.wav"
        video_path = self._resolve_video_path(assembled_dir)

        transcript_result = self.transcriber.transcribe(audio_path)
        audio_features = self._extract_audio_features(audio_path)
        frames_rgb = self._sample_video_frames(video_path)
        video_result = self.video_scorer.score(frames_rgb)

        transcript_scores = self._transcript_scores(transcript_result.text)
        audio_scores = self._audio_scores(audio_features)
        combined_scores = self._fuse_scores(
            transcript_scores=transcript_scores,
            visual_scores=video_result.category_scores,
            audio_scores=audio_scores,
        )

        primary_category = max(combined_scores.items(), key=lambda item: item[1])[0]
        risk_score = self._risk_score(combined_scores, audio_features)
        summary = self._build_summary(
            transcript=transcript_result.text,
            primary_category=primary_category,
            category_scores=combined_scores,
            audio_features=audio_features,
            manifest=manifest,
        )
        tags = self._build_tags(primary_category, combined_scores, transcript_result.text)

        text_for_embedding = self._build_text_for_embedding(
            session_meta=session_meta,
            summary=summary,
            transcript=transcript_result.text,
            category_scores=combined_scores,
            tags=tags,
        )
        text_embedding = self.text_embedder.encode(text_for_embedding)

        output_payload = {
            "event_id": str(session_meta.get("event_id") or manifest.get("event_id") or event_dir.name),
            "camera_id": str(session_meta.get("camera_id") or manifest.get("camera_id") or "unknown_camera"),
            "store_id": str(session_meta.get("store_id") or manifest.get("store_id") or "unknown_store"),
            "start_ts": safe_float(session_meta.get("started_ts") or manifest.get("started_ts")),
            "end_ts": safe_float(session_meta.get("ended_ts") or manifest.get("ended_ts")),
            "trigger_ts": safe_float(session_meta.get("trigger_ts") or manifest.get("trigger_ts")),
            "trigger_reason": str(session_meta.get("trigger_reason") or manifest.get("trigger_reason") or ""),
            "primary_category": primary_category,
            "category_scores": combined_scores,
            "risk_score": risk_score,
            "tags": tags,
            "transcript": transcript_result.text,
            "transcript_segments": transcript_result.segments,
            "summary": summary,
            "text_for_embedding": text_for_embedding,
            "text_embedding": text_embedding,
            "video_embedding": video_result.video_embedding,
            "audio_features": {
                "duration_seconds": audio_features.duration_seconds,
                "sample_rate": audio_features.sample_rate,
                "channels": audio_features.channels,
                "rms": audio_features.rms,
                "peak": audio_features.peak,
                "zero_crossing_rate": audio_features.zero_crossing_rate,
            },
            "artifacts": {
                "event_dir": str(event_dir),
                "audio_path": str(audio_path) if audio_path.exists() else None,
                "video_path": str(video_path) if video_path is not None and video_path.exists() else None,
            },
            "model_info": {
                "transcription_backend": transcript_result.backend,
                "video_backend": video_result.backend,
                "text_embedding_backend": self.text_embedder.backend,
                "video_frames_sampled": video_result.num_sampled_frames,
                "text_embedding_dim": len(text_embedding),
                "video_embedding_dim": len(video_result.video_embedding),
            },
            "debug": {
                "transcript_scores": transcript_scores,
                "visual_scores": video_result.category_scores,
                "audio_scores": audio_scores,
            },
            "generated_at": time.time(),
        }

        output_path.write_text(json.dumps(output_payload, indent=2, sort_keys=True), encoding="utf-8")
        logger.info("Wrote Slow Brain output for event_id=%s to %s", output_payload["event_id"], output_path)
        return output_path

    def _discover_event_dirs(self) -> list[Path]:
        if self.config.event_dir:
            event_dir = Path(self.config.event_dir).expanduser().resolve()
            return [event_dir]

        root = Path(self.config.processing_root).expanduser().resolve()
        if not root.exists():
            return []

        manifest_pattern = "**/manifest.json" if self.config.recursive_scan else "*/manifest.json"
        manifests = sorted(root.glob(manifest_pattern))
        return [path.parent for path in manifests]

    @staticmethod
    def _load_json(path: Path) -> dict:
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _resolve_video_path(assembled_dir: Path) -> Optional[Path]:
        if not assembled_dir.exists():
            return None
        candidates = [
            assembled_dir / "incident_video.mp4",
            assembled_dir / "incident_video.avi",
            assembled_dir / "incident_video.mov",
            assembled_dir / "incident_video.mkv",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def _sample_video_frames(self, video_path: Optional[Path]) -> list[np.ndarray]:
        if video_path is None or not video_path.exists():
            logger.warning("No assembled video found. Visual scoring will degrade.")
            return []

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.warning("Could not open video %s", video_path)
            return []

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames <= 0:
                total_frames = self.config.num_video_frames

            num_frames = min(self.config.num_video_frames, max(self.config.min_video_frames, total_frames))
            frame_indices = np.linspace(0, max(total_frames - 1, 0), num=num_frames, dtype=np.int32)

            frames_rgb: list[np.ndarray] = []
            for frame_index in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    continue
                frame_bgr = cv2.resize(
                    frame_bgr,
                    (self.config.frame_resize_width, self.config.frame_resize_height),
                    interpolation=cv2.INTER_AREA,
                )
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frames_rgb.append(frame_rgb)
            return frames_rgb
        finally:
            cap.release()

    @staticmethod
    def _extract_audio_features(audio_path: Path) -> AudioFeatures:
        if not audio_path.exists():
            return AudioFeatures()

        with wave.open(str(audio_path), "rb") as wf:
            channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)

        waveform = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        if waveform.size == 0:
            return AudioFeatures(sample_rate=sample_rate, channels=channels)

        if channels > 1:
            waveform = waveform.reshape(-1, channels).mean(axis=1)

        waveform /= 32768.0
        duration_seconds = float(len(waveform)) / float(sample_rate) if sample_rate > 0 else 0.0
        rms = float(np.sqrt(np.mean(np.square(waveform)))) if waveform.size else 0.0
        peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
        zero_crossing_rate = float(np.mean(np.abs(np.diff(np.signbit(waveform)).astype(np.float32)))) if waveform.size > 1 else 0.0

        return AudioFeatures(
            duration_seconds=duration_seconds,
            sample_rate=sample_rate,
            channels=channels,
            rms=rms,
            peak=peak,
            zero_crossing_rate=zero_crossing_rate,
        )

    @staticmethod
    def _transcript_scores(transcript: str) -> dict[str, float]:
        text = (transcript or "").lower()
        scores = {category: 0.0 for category in CATEGORY_ORDER}

        if not text:
            return scores

        for category, keywords in TRANSCRIPT_KEYWORDS.items():
            hits = 0
            for keyword in keywords:
                if keyword in text:
                    hits += text.count(keyword)
            scores[category] = min(1.0, hits / 4.0)

        # Simple phrase-level nudges.
        if "call the police" in text or "security" in text:
            scores["physical_escalation"] = max(scores["physical_escalation"], 0.55)
        if "manager" in text and ("refund" in text or "return" in text or "policy" in text):
            scores["anxiety_indicators"] = max(scores["anxiety_indicators"], 0.45)
            scores["verbal_aggression"] = max(scores["verbal_aggression"], 0.25)
        if any(token in text for token in ("yell", "shout", "scream", "fuck", "bullshit")):
            scores["verbal_aggression"] = max(scores["verbal_aggression"], 0.70)

        return normalize_scores(scores)

    @staticmethod
    def _audio_scores(audio_features: AudioFeatures) -> dict[str, float]:
        loudness = float(np.clip(audio_features.rms / 0.12, 0.0, 1.0))
        peakiness = float(np.clip(audio_features.peak / 0.95, 0.0, 1.0))
        agitation = float(np.clip((loudness * 0.7) + (peakiness * 0.3), 0.0, 1.0))

        scores = {
            "anxiety_indicators": 0.25 + 0.20 * loudness,
            "verbal_aggression": 0.15 + 0.60 * agitation,
            "posturing_intimidation": 0.10 + 0.35 * agitation,
            "physical_escalation": 0.05 + 0.45 * peakiness,
            "crowding_environmental": 0.10 + 0.25 * loudness,
        }
        return normalize_scores(scores)

    def _fuse_scores(
        self,
        *,
        transcript_scores: dict[str, float],
        visual_scores: dict[str, float],
        audio_scores: dict[str, float],
    ) -> dict[str, float]:
        fused: dict[str, float] = {}
        for category in CATEGORY_ORDER:
            fused[category] = (
                self.config.transcript_weight * float(transcript_scores.get(category, 0.0))
                + self.config.visual_weight * float(visual_scores.get(category, 0.0))
                + self.config.audio_weight * float(audio_scores.get(category, 0.0))
            )

        # Helpful category priors to keep interpretation sane.
        if fused["verbal_aggression"] >= 0.35:
            fused["anxiety_indicators"] *= 0.90
        if fused["physical_escalation"] >= 0.30:
            fused["posturing_intimidation"] *= 1.05
        return normalize_scores(fused)

    @staticmethod
    def _risk_score(category_scores: dict[str, float], audio_features: AudioFeatures) -> int:
        weighted = (
            0.20 * category_scores.get("anxiety_indicators", 0.0)
            + 0.65 * category_scores.get("verbal_aggression", 0.0)
            + 0.75 * category_scores.get("posturing_intimidation", 0.0)
            + 1.00 * category_scores.get("physical_escalation", 0.0)
            + 0.50 * category_scores.get("crowding_environmental", 0.0)
        )
        loudness_boost = min(0.15, audio_features.rms * 0.8)
        risk = int(round(100.0 * float(np.clip(weighted + loudness_boost, 0.0, 1.0))))
        return max(0, min(100, risk))

    @staticmethod
    def _build_summary(
        *,
        transcript: str,
        primary_category: str,
        category_scores: dict[str, float],
        audio_features: AudioFeatures,
        manifest: dict,
    ) -> str:
        top_two = sorted(category_scores.items(), key=lambda item: item[1], reverse=True)[:2]
        top_text = ", ".join(f"{name}={score:.2f}" for name, score in top_two)
        trigger_reason = str(manifest.get("trigger_reason", "")).strip()
        transcript_preview = compact_text(transcript, max_chars=180)
        audio_note = f"rms={audio_features.rms:.3f}, peak={audio_features.peak:.3f}"

        parts = [
            f"Primary category: {primary_category}.",
            f"Top category scores: {top_text}.",
            f"Audio intensity: {audio_note}.",
        ]
        if trigger_reason:
            parts.append(f"Edge trigger: {trigger_reason}.")
        if transcript_preview:
            parts.append(f"Transcript excerpt: {transcript_preview}")
        return " ".join(parts).strip()

    @staticmethod
    def _build_tags(primary_category: str, category_scores: dict[str, float], transcript: str) -> list[str]:
        tags = [primary_category]
        for category, score in sorted(category_scores.items(), key=lambda item: item[1], reverse=True):
            if category != primary_category and score >= 0.20:
                tags.append(category)
        lower = transcript.lower()
        if any(token in lower for token in ("manager", "refund", "return", "policy")):
            tags.append("customer_service_context")
        if any(token in lower for token in ("security", "police")):
            tags.append("security_mentioned")
        if any(token in lower for token in ("yell", "shout", "scream", "fuck", "bullshit")):
            tags.append("raised_voice_or_profanity")
        # De-duplicate while preserving order.
        return list(dict.fromkeys(tags))

    @staticmethod
    def _build_text_for_embedding(
        *,
        session_meta: dict,
        summary: str,
        transcript: str,
        category_scores: dict[str, float],
        tags: list[str],
    ) -> str:
        score_text = "; ".join(f"{name}:{score:.3f}" for name, score in category_scores.items())
        fields = [
            f"store_id: {session_meta.get('store_id', 'unknown_store')}",
            f"camera_id: {session_meta.get('camera_id', 'unknown_camera')}",
            f"trigger_reason: {session_meta.get('trigger_reason', '')}",
            f"tags: {', '.join(tags)}",
            f"category_scores: {score_text}",
            f"summary: {summary}",
            f"transcript: {compact_text(transcript, max_chars=1200)}",
        ]
        return "\n".join(fields).strip()


def normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    clipped = {key: max(0.0, float(value)) for key, value in scores.items()}
    total = sum(clipped.values())
    if total <= 0:
        uniform = 1.0 / max(1, len(clipped))
        return {key: uniform for key in clipped}
    return {key: value / total for key, value in clipped.items()}


def safe_float(value: object) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def compact_text(text: str, max_chars: int) -> str:
    norm = re.sub(r"\s+", " ", (text or "").strip())
    if len(norm) <= max_chars:
        return norm
    return norm[: max(0, max_chars - 1)].rstrip() + "…"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Process finalized incident folders into Slow Brain outputs.")
    parser.add_argument("--event-dir", type=str, default=None, help="Path to a single finalized event directory.")
    parser.add_argument(
        "--processing-root",
        type=str,
        default="./processing_node_output/events",
        help="Root directory containing event folders.",
    )
    parser.add_argument("--recursive-scan", action="store_true", help="Recursively scan for manifest.json files.")
    parser.add_argument("--allow-unfinalized", action="store_true", help="Process events even if manifest.finalized is false.")
    parser.add_argument("--no-overwrite", action="store_true", help="Do not overwrite existing slow_brain_output.json files.")
    parser.add_argument("--num-video-frames", type=int, default=12, help="How many frames to sample from the video.")
    parser.add_argument("--whisper-model", type=str, default="base", help="OpenAI Whisper model size, if used.")
    parser.add_argument(
        "--faster-whisper-model",
        type=str,
        default="small",
        help="faster-whisper model size, if used.",
    )
    parser.add_argument(
        "--disable-xclip-first",
        action="store_true",
        help="Skip X-CLIP and go straight to CLIP or heuristic fallback.",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> SlowBrainConfig:
    return SlowBrainConfig(
        processing_root=args.processing_root,
        event_dir=args.event_dir,
        recursive_scan=bool(args.recursive_scan),
        require_finalized=not bool(args.allow_unfinalized),
        overwrite_existing=not bool(args.no_overwrite),
        num_video_frames=max(1, int(args.num_video_frames)),
        whisper_model_size=str(args.whisper_model),
        faster_whisper_model_size=str(args.faster_whisper_model),
        use_xclip_first=not bool(args.disable_xclip_first),
    )


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    config = config_from_args(args)
    worker = SlowBrainWorker(config)
    return worker.run()


if __name__ == "__main__":
    raise SystemExit(main())
