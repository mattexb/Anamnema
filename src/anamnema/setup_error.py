"""The one error every setup and settings failure raises."""


class SetupError(ValueError):
    """Setup cannot safely interpret an input or perform the requested operation."""
