"""
artifactStore.py — Authoritative, Secure Artifact Management for SonicCore.

Responsibilities:
  1. Path Containment: Guarantees all artifacts reside strictly within the designated
     storage root. Protects against directory traversal (../) and absolute-path injection.
  2. Opaque Reference Mapping: Issues unique, tamper-resistant artifact IDs (e.g. art_...)
     and maps them to physical files. Prevents components from passing arbitrary host paths.
  3. Safe Filename Sanitization: Normalizes filenames and assigns unique suffixes to
     prevent silent overwrites and collisions.
  4. Attachment Resolution: Resolves email attachments strictly through registered artifact IDs,
     refusing arbitrary local filesystem references.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import re
import time
from typing import Dict, Optional
import uuid

logger = logging.getLogger("SonicCore.ArtifactStore")

DEFAULT_ARTIFACT_DIR = Path("./artifacts").resolve()

# Prohibited filename characters on Windows and POSIX
ILLEGAL_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    """Immutable metadata record for an authorized artifact."""
    artifact_id: str
    filename: str
    file_path: Path
    mime_type: str
    file_size_bytes: int
    created_at: float = field(default_factory=time.time)


class ArtifactSecurityError(ValueError):
    """Raised when an artifact operation violates filesystem containment or reference policies."""
    pass


class ArtifactStore:
    """Thread-safe containment manager for generated files (.docx, .xlsx, etc.)."""

    def __init__(self, base_dir: Path | str = DEFAULT_ARTIFACT_DIR) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._artifacts: dict[str, ArtifactRecord] = {}

    def sanitize_filename(self, filename: str, fallback_stem: str = "artifact", required_ext: Optional[str] = None) -> str:
        """Sanitizes user/LLM supplied filename, stripping traversal and illegal characters."""
        clean = Path(filename).name  # Strips any leading directories
        clean = ILLEGAL_FILENAME_CHARS.sub("_", clean).strip(". ")

        if not clean:
            clean = fallback_stem

        p = Path(clean)
        stem = p.stem or fallback_stem
        ext = p.suffix

        if required_ext:
            if not required_ext.startswith("."):
                required_ext = f".{required_ext}"
            ext = required_ext

        return f"{stem}{ext}"

    def allocate_artifact_path(
        self,
        requested_filename: str,
        mime_type: str = "application/octet-stream",
        required_ext: Optional[str] = None,
    ) -> tuple[str, Path]:
        """Allocates an opaque artifact ID and a collision-proof, verified path inside base_dir."""
        artifact_id = f"art_{uuid.uuid4().hex[:12]}"
        safe_name = self.sanitize_filename(requested_filename, required_ext=required_ext)

        p = Path(safe_name)
        stem = p.stem
        ext = p.suffix

        # Server-generated unique filename: <stem>_<short_id><ext>
        unique_filename = f"{stem}_{uuid.uuid4().hex[:8]}{ext}"
        target_path = (self.base_dir / unique_filename).resolve()

        # Strict containment verification
        self._verify_containment(target_path)

        return artifact_id, target_path

    def register_artifact(
        self,
        artifact_id: str,
        file_path: Path | str,
        filename: str,
        mime_type: str = "application/octet-stream",
    ) -> ArtifactRecord:
        """Registers a completed file into the authoritative artifact registry."""
        resolved = Path(file_path).resolve()
        self._verify_containment(resolved)

        if not resolved.exists():
            raise FileNotFoundError(f"Cannot register non-existent artifact file: {resolved}")

        size = resolved.stat().st_size
        record = ArtifactRecord(
            artifact_id=artifact_id,
            filename=filename,
            file_path=resolved,
            mime_type=mime_type,
            file_size_bytes=size,
            created_at=time.time(),
        )
        self._artifacts[artifact_id] = record
        logger.info("ArtifactStore: Registered artifact %s (%s, %d bytes)", artifact_id, filename, size)
        return record

    def hydrate_artifact(self, record: ArtifactRecord) -> bool:
        """Restores a previously persisted artifact record if it safely exists inside base_dir."""
        resolved = Path(record.file_path).resolve()
        self._verify_containment(resolved)
        if not resolved.is_file():
            return False
        if record.artifact_id in self._artifacts:
            return True
        restored = ArtifactRecord(
            artifact_id=record.artifact_id,
            filename=self.sanitize_filename(record.filename),
            file_path=resolved,
            mime_type=record.mime_type,
            file_size_bytes=resolved.stat().st_size,
            created_at=record.created_at,
        )
        self._artifacts[record.artifact_id] = restored
        logger.info("ArtifactStore: Rehydrated artifact %s (%s)", restored.artifact_id, restored.filename)
        return True

    def get_artifact(self, artifact_id: str) -> Optional[ArtifactRecord]:
        """Retrieves an artifact record by its opaque identifier."""
        return self._artifacts.get(artifact_id)

    def resolve_attachment(self, attachment_ref: str) -> ArtifactRecord:
        """Authoritatively resolves an attachment reference.
        
        Strictly requires attachment_ref to be an artifact_id issued by ArtifactStore.
        Arbitrary local filesystem paths or path traversals are refused immediately.
        """
        clean_ref = attachment_ref.strip()
        if not clean_ref:
            raise ArtifactSecurityError("Attachment reference cannot be empty.")

        # Check registered artifact_id
        if clean_ref in self._artifacts:
            record = self._artifacts[clean_ref]
            if not record.file_path.exists():
                raise FileNotFoundError(f"Artifact {clean_ref} file missing from disk: {record.file_path}")
            return record

        raise ArtifactSecurityError(
            f"Security violation: Attachment reference '{clean_ref}' is not an authorized artifact. "
            "Arbitrary host filesystem paths cannot be attached to communications."
        )

    def _verify_containment(self, path: Path) -> None:
        """Verifies that a resolved path is strictly within the base_dir root."""
        try:
            is_relative = path.is_relative_to(self.base_dir)
        except AttributeError:
            # Python < 3.9 fallback
            try:
                path.relative_to(self.base_dir)
                is_relative = True
            except ValueError:
                is_relative = False

        if not is_relative:
            logger.error("ArtifactStore: Path traversal attempted! '%s' is outside base '%s'", path, self.base_dir)
            raise ArtifactSecurityError(f"Path traversal rejected: '{path}' escapes artifact directory.")
