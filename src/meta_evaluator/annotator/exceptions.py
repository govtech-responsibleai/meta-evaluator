"""Custom exceptions for the annotator module."""

from meta_evaluator.common.error_constants import ANNOTATOR_NAME_TOO_LONG_MSG


class AnnotationError(Exception):
    """Base exception for all annotation-related errors."""

    def __init__(self, message: str):
        """Initialize the exception with a message.

        Args:
            message: The error message.
        """
        self.message = message
        super().__init__(self.message)


class AnnotatorInitializationError(AnnotationError):
    """Exception raised when the annotator app faces initialization errors."""

    def __init__(self, part: str):
        """Initialize the exception."""
        super().__init__(f"Initialization error: No {part} initialized")


class NameValidationError(AnnotationError):
    """Exception raised when annotator name validation fails."""

    def __init__(self):
        """Initialize the exception."""
        super().__init__("Missing annotator name")


class AnnotatorNameTooLongError(AnnotationError):
    """Exception raised when an annotator name is larger than the limit."""

    def __init__(self):
        """Initialize the exception."""
        super().__init__(ANNOTATOR_NAME_TOO_LONG_MSG)


class SessionLimitError(AnnotationError):
    """Exception raised when no session can be evicted to make space."""

    def __init__(self, max_sessions: int):
        """Initialize the exception."""
        super().__init__(
            f"Session limit of {max_sessions} reached and no session can be "
            "evicted safely. Try again later."
        )


class AnnotationValidationError(AnnotationError):
    """Exception raised when annotation validation fails."""

    def __init__(self, field: str, error: Exception):
        """Initialize the exception."""
        super().__init__(f"Error processing annotation for {field}: {error}")


class SaveError(AnnotationError):
    """Exception raised when saving annotations fails."""

    def __init__(
        self,
        message: str,
        filepath: str | None = None,
    ):
        """Initialize the exception."""
        super().__init__(f"{message}: {filepath}")


class PortOccupiedError(AnnotationError):
    """Exception raised when the specified port is already in use."""

    def __init__(self, port: str | int):
        """Initialize the exception."""
        super().__init__(
            f"Port {port} is already in use. Please specify a different port.",
        )
