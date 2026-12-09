"""Trusted IRS resource tools for tax education."""

from html.parser import HTMLParser
from urllib.parse import urlparse
from urllib.request import Request, urlopen

IRS_RESOURCE_CATALOG: tuple[dict[str, str | tuple[str, ...]], ...] = (
    {
        "title": "IRS: Tax benefits for education",
        "url": "https://www.irs.gov/credits-deductions/individuals/education",
        "keywords": ("education", "student", "tuition", "529"),
    },
    {
        "title": "IRS: Credits and deductions",
        "url": "https://www.irs.gov/credits-deductions",
        "keywords": (
            "credit",
            "deduction",
            "deductions",
            "itemize",
            "standard deduction",
        ),
    },
    {
        "title": "IRS: Retirement plans",
        "url": "https://www.irs.gov/retirement-plans",
        "keywords": ("retirement", "401k", "401(k)", "pension"),
    },
    {
        "title": "IRS: Individual retirement arrangements",
        "url": "https://www.irs.gov/retirement-plans/individual-retirement-arrangements-iras",
        "keywords": ("ira", "traditional ira", "roth ira", "individual retirement"),
    },
    {
        "title": "IRS: Filing requirements",
        "url": "https://www.irs.gov/filing",
        "keywords": ("file", "filing", "tax return", "return", "deadline"),
    },
    {
        "title": "IRS: Publication 17",
        "url": "https://www.irs.gov/publications/p17",
        "keywords": ("income", "tax", "taxable", "withholding", "general"),
    },
)


ALLOWED_IRS_HOSTS = {"irs.gov", "www.irs.gov"}


class _VisibleTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._ignored_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "nav", "footer"}:
            self._ignored_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "nav", "footer"} and self._ignored_depth:
            self._ignored_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._ignored_depth:
            text = " ".join(data.split())
            if text:
                self.parts.append(text)


def is_allowed_irs_url(url: str) -> bool:
    """Return whether a URL is exactly present in the IRS allowlist."""
    return any(resource["url"] == url for resource in IRS_RESOURCE_CATALOG)


def select_irs_resources(query: str, limit: int = 2) -> list[dict[str, str]]:
    """Select relevant allowlisted IRS resources for a tax query."""
    normalized = query.lower()
    ranked: list[tuple[int, dict[str, str]]] = []

    for resource in IRS_RESOURCE_CATALOG:
        keywords = resource["keywords"]
        if not isinstance(keywords, tuple):
            continue
        title = str(resource["title"])
        url = str(resource["url"])
        score = sum(1 for keyword in keywords if keyword in normalized)
        if score:
            ranked.append((score, {"title": title, "url": url}))

    ranked.sort(key=lambda item: (-item[0], item[1]["title"]))
    if ranked:
        return [resource for _, resource in ranked[:limit]]

    publication = next(
        (
            {"title": str(resource["title"]), "url": str(resource["url"])}
            for resource in IRS_RESOURCE_CATALOG
            if str(resource["title"]).startswith("IRS: Publication 17")
        ),
        None,
    )
    return [publication] if publication else []


def fetch_irs_resource(
    title: str,
    url: str,
    timeout_seconds: float = 8.0,
) -> dict[str, str]:
    """Fetch visible text from one allowlisted IRS resource."""
    if not is_allowed_irs_url(url):
        return {"title": title, "url": url, "error": "Resource URL is not allowlisted."}

    parsed_url = urlparse(url)
    if parsed_url.scheme != "https" or parsed_url.hostname not in ALLOWED_IRS_HOSTS:
        return {"title": title, "url": url, "error": "Resource URL is not trusted."}

    try:
        request = Request(
            url,
            headers={"User-Agent": "FinWise-AI/1.0 (educational prototype)"},
        )
        with urlopen(request, timeout=timeout_seconds) as response:
            final_url = response.geturl()
            status = getattr(response, "status", 200)
            final_host = urlparse(final_url).hostname
            if status >= 400 or final_host not in ALLOWED_IRS_HOSTS:
                return {
                    "title": title,
                    "url": url,
                    "error": "IRS resource returned an invalid or inaccessible response.",
                }
            charset = response.headers.get_content_charset() or "utf-8"
            html = response.read(500_000).decode(charset, errors="replace")
    except (OSError, TimeoutError, UnicodeDecodeError, ValueError) as exc:
        return {
            "title": title,
            "url": url,
            "error": f"IRS resource could not be retrieved: {type(exc).__name__}",
        }

    parser = _VisibleTextParser()
    parser.feed(html)
    text = " ".join(parser.parts)
    if not text:
        return {
            "title": title,
            "url": url,
            "error": "IRS resource contained no usable text.",
        }

    return {"title": title, "url": url, "text": text[:12_000]}


def get_irs_resources(query: str, limit: int = 2) -> list[dict[str, str]]:
    """Retrieve relevant text from allowlisted IRS resources."""
    resources: list[dict[str, str]] = []
    for resource in select_irs_resources(query, limit=limit):
        fetched = fetch_irs_resource(resource["title"], resource["url"])
        resources.append(fetched)
    return resources
