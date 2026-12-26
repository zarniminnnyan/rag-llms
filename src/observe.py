from phoenix.otel import register

def setup_tracing():
    """Initialize Phoenix tracing."""
    return register(
        project_name="support-agent",
        endpoint="http://localhost:6006/v1/traces",
        protocol="http/protobuf",
        auto_instrument=True,
    )
