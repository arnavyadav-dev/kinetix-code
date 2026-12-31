"""Application configuration and secret management."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path 
import tomllib
from typing import Any

import tomli_w
from pydantic import BaseModel, ConfigDict, Field

KINETIX_HOME: Path = Path.home() / ".kinetix"
CONFIG_PATH: Path = KINETIX_HOME / "config.toml"
CREDENTIALS_PATH: Path = KINETIX_HOME / "credentials.toml"

_KEYRING_SERVICE_NAME = "kinetix-code"
_DIRECTORY_PERMISSION_MODE = 0o700
_FILE_PERMISSION_MODE = 0o600

_ENV_VAR_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

class KinetixSettingsError(RuntimeError):
    """Raised when application settings cannot be read or written."""

class KinetixConfig(BaseModel):
    """Validated application configuration."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    default_model: str = Field(
        default="deepseek/deepseek-chat",
        min_length=1,
    )

    fast_model: str = Field(
        default="gemini/gemini-2.5-flash",
        min_length=1,
    )

    api_base: str | None = None 

    max_context_tokens: int = Field(
        default=64000,
        gt=0,
    )

    compaction_threshold: float = Field(
        default=0.75,
        gt=0.0,
        le=1.0,
    )

    command_timeout_sec: int = Field(
        default=120,
        gt=0,
    )

    max_output_lines: int = Field(
        default=200,
        gt=0,
    )

    auto_approve_reads: bool = True

def _make_directory_private(directory: Path) -> None:
    """Create a directory and restrict its permissions where supported."""

    directory.mkdir(
        parents=True,
        exist_ok=True,
        mode=_DIRECTORY_PERMISSION_MODE,
    )

    try:
        directory.chmod(_DIRECTORY_PERMISSION_MODE)
    except(OSError, NotImplementedError):
        # Some platforms do not support POSIX-style permissions.
        pass


def _make_file_private(file_path: Path) -> None:
    """Restrict file permissions where the operating system supports it."""

    try:
        file_path.chmod(_FILE_PERMISSION_MODE)
    except(OSError, NotImplementedError):
        pass
def _write_toml_atomically(
    file_path: Path,
    data: dict[str, Any],
) -> None:
    """

    Serialize TOML and replace the destination atomically.

    The temporary file is created in the destination directory so that
    os.replace() operates on the same filesystem.
    """

    _make_directory_private(file_path.parent)

    serialized_data = tomli_w.dumps(data)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{file_path.name}.",
        suffix=".tmp",
        dir=file_path.parent,
    )

    temporary_path = Path(temporary_name)

    try:
        fchmod = getattr(os, "fchmod", None)

        if fchmod is not None:
            try:
                fchmod(descriptor, _FILE_PERMISSION_MODE)
            except OSError:
                pass
        stream = os.fdopen(
            descriptor,
            mode="w",
            encoding="utf-8",
            newline="\n",
        )

        # Ownership of descriptor has been transferred to the stream.
        descriptor = -1

        with stream:
            stream.write(serialized_data)
            stream.flush()
            os.fsync(stream.fileno())

        _make_file_private(temporary_path)

        os.replace(temporary_path, file_path)

        _make_file_private(file_path)

    except BaseException:
        if descriptor >= 0:
            try:
                os.close(descriptor)
            except OSError:
                pass

        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass

        raise

def load_config() -> KinetixConfig:
    """
    Load and validate the application configuration.

    Returns default settings when config.toml does not exists.
    Invalid TOML and invalid configuration values are reported explicitaly.
    """

    try:
        with CONFIG_PATH.open("rb") as config_file:
            config_data = tomllib.load(config_file)
    except FileNotFoundError:
        return KinetixConfig()

    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise KinetixSettingsError(
            f"Unable to load configuration from{CONFIG_PATH}: {exc}"
        ) from exc 
    if not isinstance(config_data, dict):
        raise KinetixSettingsError(
            f"Configuration file must contain a TOML table: {CONFIG_PATH} "
        )
    return KinetixConfig.model_validate(config_data)

def save_config(config: KinetixConfig) -> None:
    """
    Validate and atomically save application configuration.

    None values are omitted because TOML does not support null values.
    """

    config_data = config.model_dump(
        mode="python",
        exclude_none=True,
    )
    try:
        _write_toml_atomically(CONFIG_PATH, config_data)

    except OSError as exc:
        raise KinetixSettingsError(
            f"Unable to save configuration to {CONFIG_PATH}: {exc}"
        ) from exc


def _validate_provider_env_var(provider_env_var: str) -> None:
    """Ensure a provider environment variable has a valid name."""

    if not isinstance(provider_env_var, str):
        raise TypeError("provider_env_var must be a string")

    if not _ENV_VAR_PATTERN.fullmatch(provider_env_var):
        raise ValueError(
            "provider_env_var must be a valid environment variable name"
        )


def _load_credentials() -> dict[str, str]:
    """Read API credentials from the fallback TOML file."""

    try:
        with CREDENTIALS_PATH.open("rb") as credentials_file:
            credentials_data = tomllib.load(credentials_file)

    except FileNotFoundError:
        return {}

    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise KinetixSettingsError(
            f"Unable to read credentials from {CREDENTIALS_PATH}: {exc}"
        ) from exc

    if not isinstance(credentials_data, dict):
        raise KinetixSettingsError(
            f"Credentials file must contain a TOML table: {CREDENTIALS_PATH}"
        )

    return {
        key: value
        for key, value in credentials_data.items()
        if isinstance(key,str) and isinstance(value,str)
    }


def get_api_key(provider_env_var: str) -> str | None:
    """
    Resolve and API key using three fallback levels.

    Resolution order:
        1. Environment variable.
        2. operating-system keyring.
        3. ~/.kinetix/credentials.toml.

    keyring backend errors are intentionally handled without interuptting
    application startup.
    """

    _validate_provider_env_var(provider_env_var)

    # Step 1: Environment variable.
    environment_key = os.environ.get(provider_env_var)

    if environment_key:
        return environment_key

    # Step 2: Operating-system keyring.
    try:
        import keyring

        keyring_key = keyring.get_password(
            _KEYRING_SERVICE_NAME,
            provider_env_var,
        )

        if keyring_key:
            return keyring_key

    except Exception:
        # Keyring may be unavailable, misconfigured, or have no backend.
        pass

    # Step 3: Local credentials TOML.
    try:
        credentials = _load_credentials()
    except KinetixSettingsError:
        return None

    return credentials.get(provider_env_var)


def set_api_key(
    provider_env_var: str,
    value: str,
) -> None:
    """
    Store an API key securely.

    The keyring is preferred. If the keyring is unavailable or its backend
    fails, the key is stored in credentials.toml with restrictive
    permissions where supported.
    """

    _validate_provider_env_var(provider_env_var)

    if not isinstance(value, str):
        raise TypeError("API key value must be a string")
    if not value.strip():
        raise ValueError("API key value cannot be empty")

    # Prefer the operating-system credential store.
    try:
        import keyring

        keyring.set_password(
            _KEYRING_SERVICE_NAME,
            provider_env_var,
            value,
        )

        return

    except Exception:
        # Fall back to the local credentials file.
        pass

    credentials = _load_credentials()
    credentials[provider_env_var] = value

    try:
        _write_toml_atomically(
            CREDENTIALS_PATH,
            credentials,
        )

    except OSError as exc:
        raise KinetixSettingsError(
            f"Unable to save credentials to {CREDENTIALS_PATH}: {exc}"
        ) from exc
