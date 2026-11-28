from app.providers.registry import build_providers


def test_requires_key_and_model():
    assert build_providers({"GROQ_API_KEY": "k"}) == {}
    assert build_providers({"GROQ_MODEL": "m"}) == {}
    assert set(build_providers({"GROQ_API_KEY": "k", "GROQ_MODEL": "m"})) == {"groq"}


def test_cloudflare_needs_account_and_builds_url():
    env = {"CLOUDFLARE_API_KEY": "k", "CLOUDFLARE_MODEL": "m"}
    assert build_providers(env) == {}
    p = build_providers({**env, "CLOUDFLARE_ACCOUNT_ID": "abc"})["cloudflare"]
    assert "/accounts/abc/ai/v1" in p.base_url


def test_rpm_and_base_url_override():
    p = build_providers({"GROQ_API_KEY": "k", "GROQ_MODEL": "m", "GROQ_RPM": "20", "GROQ_BASE_URL": "http://x/v1"})["groq"]
    assert p.health.rpm_limit == 20 and p.base_url == "http://x/v1"
