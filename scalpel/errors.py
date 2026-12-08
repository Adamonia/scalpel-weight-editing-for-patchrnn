"""One error type for everything the user or the agent can cause. The tools return it as {"error": ...}."""


class ScalpelError(Exception):
    pass
