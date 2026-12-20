"""Use the same provider wiring for the desktop, background and CLI processes."""


def main():
    """Register packaged local capabilities before selecting a provider."""
    from evoninfer import cli
    from evoninfer.engine import metal_route

    metal_route.register()
    return cli.main()
