"""
Abacus Digital - Approved Company Profile and Question Matchers.

Single source of truth for stable, approved company facts and routing helpers.
Keep stable company facts here instead of scattering them across prompts,
templates, and retrieval code.
"""

import difflib
import re
from typing import Dict, List, Optional


COMPANY_NAME = "Abacus Digital"
COMPANY_POSITIONING = "Digital Growth & Technology Management Partner for SMBs"
COMPANY_HEADQUARTERS = "Kolkata, India"
COMPANY_CLIENT_MARKETS = "the US and Europe"
COMPANY_BASE_URL = "https://www.abacusdigital.net"
COMPANY_SERVICES_URL = COMPANY_BASE_URL + "/all-services"
COMPANY_BLOG_URL = COMPANY_BASE_URL + "/blog"

# Verified official service lineup. The first seven lines have dedicated pages on
# the website; the remaining capability areas are presented on /all-services.
OFFICIAL_SERVICE_CATALOG: List[Dict[str, str]] = [
    {
        "name": "Web Solutions",
        "url": COMPANY_SERVICES_URL,
        "description": "web strategy, websites, web applications, and related digital solutions",
    },
    {
        "name": "Web Design & Development",
        "url": COMPANY_BASE_URL + "/all-services/web-design-and-development",
        "description": "high-performance, responsive websites and web applications",
    },
    {
        "name": "AI & Automation",
        "url": COMPANY_BASE_URL + "/all-services/ai-agents-and-automation",
        "description": "AI development and business process automation",
    },
    {
        "name": "Lead Generation",
        "url": COMPANY_BASE_URL + "/all-services/lead-generation-and-performance-marketing",
        "description": "lead generation through campaigns, funnels, and conversion optimization",
    },
    {
        "name": "Performance Marketing",
        "url": COMPANY_BASE_URL + "/all-services/lead-generation-and-performance-marketing",
        "description": "performance marketing through ads, funnels, and conversion optimization",
    },
    {
        "name": "Brand Identity",
        "url": COMPANY_BASE_URL + "/all-services/brand-identity",
        "description": "brand identity design, visual systems, and messaging",
    },
    {
        "name": "Cybersecurity",
        "url": COMPANY_BASE_URL + "/all-services/cybersecurity",
        "description": "cybersecurity to protect digital assets and maintain business continuity",
    },
    {
        "name": "Digital Business Transformation",
        "url": COMPANY_SERVICES_URL,
        "description": "multi-service digital transformation combining strategy, automation, and digital infrastructure",
    },
    {
        "name": "Software Solutions",
        "url": COMPANY_SERVICES_URL,
        "description": "custom software and internal tooling delivered alongside web and AI capabilities",
    },
    {
        "name": "Engineering Services",
        "url": COMPANY_BASE_URL + "/all-services/engineering-services",
        "description": "engineering design, analysis, and related technical services",
    },
    {
        "name": "Social Media Marketing & Management",
        "url": COMPANY_BASE_URL + "/all-services/social-media-marketing-management",
        "description": "social media marketing and content management focused on brand value and engagement",
    },
]

OFFICIAL_SERVICE_NAMES: List[str] = [item["name"] for item in OFFICIAL_SERVICE_CATALOG]
COMPANY_SERVICES_PROMPT = "\n".join("- " + name for name in OFFICIAL_SERVICE_NAMES)


def _join_names(names: List[str]) -> str:
    if len(names) == 2:
        return names[0] + " and " + names[1]
    return ", ".join(names[:-1]) + ", and " + names[-1]


def get_official_service_catalog() -> List[Dict[str, str]]:
    return [dict(item) for item in OFFICIAL_SERVICE_CATALOG]


def get_official_service_names() -> List[str]:
    return list(OFFICIAL_SERVICE_NAMES)


def company_location_answer() -> str:
    return (
        "We're based in Kolkata, India. We work with clients across the US and "
        "Europe."
    )


def company_identity_answer(message: str = "") -> str:
    prefix = ""
    if normalize_company_text(message).startswith("who are you"):
        prefix = "I'm Abby, Abacus Digital's AI assistant. "

    return (
        prefix
        + "We're Abacus Digital, a Digital Growth & Technology Management "
        "Partner headquartered in Kolkata, India. We work with SMBs (small "
        "and mid-sized businesses) across the US and Europe, partnering with them "
        "to strengthen their digital presence, generate growth, and make "
        "technology work better for their business. We work hand in hand "
        "with our clients, helping them move forward with the right digital, "
        "technical, and business solutions."
    )
def company_services_answer() -> str:
    services = []

    for item in OFFICIAL_SERVICE_CATALOG:
        services.append(
            "[" + item["name"] + "](" + item["url"] + ")"
        )

    return (
        "We help SMBs across the US and Europe with digital growth, "
        "technology, and business transformation. Our services include "
        + ", ".join(services)
        + "."
    )
def company_markets_answer() -> str:
    return (
        "Yes. We work with small and mid-sized businesses (SMBs) across the US and "
        "Europe. Our headquarters is in Kolkata, India, and we work hand in hand "
        "with clients as a long-term Digital Growth & Technology Management Partner."
    )


def company_negative_services_answer() -> str:
    return (
        "Easier to tell you what we do. We cover " + _join_names(OFFICIAL_SERVICE_NAMES)
        + ". If something you need isn't on that list, just tell me and I'll be "
        "straight with you about whether it's our wheelhouse."
    )


# Common chat shorthand and predictable typos. Normalization is intentionally
# small and deterministic: enough to route natural company questions reliably.
_TYPO_WORDS = {
    "locted": "located",
    "locatd": "located",
    "locaton": "location",
    "compny": "company",
    "companyy": "company",
    "headquaters": "headquarters",
    "headquartrs": "headquarters",
    "servies": "services",
    "servics": "services",
    "servise": "service",
    "servises": "services",
    "testimonal": "testimonial",
    "testimonals": "testimonials",
    "casestudy": "case study",
    "projectss": "projects",
    "establised": "established",
    "esatblished": "established",
    "busines": "business",
    "bisuness": "business",
}
_TOKEN_REPLACEMENTS = {
    "u": "you",
    "ypou": "you",
    "ur": "your",
    "r": "are",
    "pls": "please",
    "plz": "please",
    "wat": "what",
    "wht": "what",
    "wher": "where",
    "whr": "where",
    "hv": "have",
    "abt": "about",
    "ofer": "offer",
    "ofr": "offer",
    "wrk": "work",
    "compnay": "company",
}
# Words that carry routing intent. A token close to one of these is treated as
# a normal spelling mistake, not as a new word. This keeps natural typing
# errors from bypassing the routing helpers without hardcoding whole questions.
_ROUTING_VOCAB = tuple(sorted({
    "about", "abacus", "established", "based", "business", "businesses",
    "case", "companies", "company", "contact", "contacts", "client",
    "clients", "completed", "dedicated", "delivered", "delivery", "digital",
    "experience", "founded", "headquartered", "headquarters", "india",
    "industry", "located", "location", "maintenance", "manufacturing",
    "offer", "offers", "ongoing", "operating", "point", "process",
    "processes", "projects", "provide", "provides", "services", "support",
    "team", "teams", "testimonial", "testimonials", "timeline", "timelines",
    "website", "websites", "work", "worked", "works",
}))
_LEADING_FILLERS = frozenset({
    "hi", "hello", "hey", "hiya", "ok", "okay", "so", "well", "um", "uh",
    "btw", "quick", "question", "also", "and",
})


def normalize_company_text(message: str) -> str:
    text = (message or "").lower().replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("u.s.", "us").replace("u.k.", "uk")
    text = (
        text.replace("what's", "what is")
        .replace("whats", "what is")
        .replace("who's", "who is")
        .replace("where's", "where is")
        .replace("wheres", "where is")
        .replace("don't", "do not")
        .replace("dont", "do not")
        .replace("can't", "can not")
        .replace("cant", "can not")
    )
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = []
    for token in text.split():
        token = _TYPO_WORDS.get(token, token)
        token = _TOKEN_REPLACEMENTS.get(token, token)
        if (
            token
            and len(token) >= 4
            and token not in _ROUTING_VOCAB
            and token not in _LEADING_FILLERS
            and token not in {"what", "where", "when", "which", "with", "have",
                             "does", "your", "this", "that", "they", "them",
                             "from", "into", "over", "also", "just", "like"}
        ):
            close = difflib.get_close_matches(token, _ROUTING_VOCAB, n=1, cutoff=0.84)
            if close:
                token = close[0]
        if token:
            tokens.append(token)
    while tokens and tokens[0] in _LEADING_FILLERS:
        tokens.pop(0)
    return " ".join(tokens)


_LOCATION_PATTERNS = (
    r"\bwhere (?:are|is) (?:you|your team|your office|your offices|your company|the company|this company|your business|the business|this business|abacus(?: digital)?) (?:based|located|headquartered|at)\b",
    r"\bwhere is (?:your office|your offices|the office|your company|the company|this company|your business|the business|this business|abacus(?: digital)?)\b",
    r"\bwhere (?:are|is) (?:you|your team) from\b",
    r"\bwhere (?:do|does) (?:you|abacus(?: digital)?|the company|this company|your company|the business|this business|your business) (?:operate|work) from\b",
    r"\b(?:what|which) (?:is )?(?:your|the company's|the company s|this company's|this company s|abacus(?: digital)?'s|abacus(?: digital)? s) (?:company )?(?:location|headquarters|head office|city)\b",
    r"\b(?:what|which) (?:is )?(?:your|the|this) team(?:'s| s)? (?:location|headquarters|head office|city|based)\b",
    r"\b(?:what|which) city (?:are you|is (?:abacus(?: digital)?|the company|this company|your company))\b",
    r"\b(?:what|which) country (?:are you|is (?:abacus(?: digital)?|the company|this company|your company)) (?:in|from|based in|located in|headquartered in)\b",
    r"\b(?:are|is) (?:you|abacus(?: digital)?|the company|this company) (?:based |located )?in (?:india|kolkata|the us|the usa|the united states|the uk|europe)\b",
    r"^where are you$",
)

_SERVICE_LIST_PATTERNS = (
    r"^(?:what|which)(?: all| other| are the| are your| are all the)? services\b",
    r"^what are (?:all )?(?:of )?(?:your |the )?services\b",
    r"\b(?:list|show|tell me|give me)(?: me)?(?: about)?(?: all)?(?: of)?(?: your| the| our| abacus(?: digital)?'s)? services\b",
    r"\b(?:complete|full|entire) (?:list|range|lineup) of (?:your |our |the )?services\b",
    r"\ball (?:of )?(?:your|the) services\b",
    r"^what do you (?:guys )?(?:offer|provide)$",
    r"^what (?:does|do) (?:abacus(?: digital)?|your company|you) (?:offer|provide)$",
    r"\bwhat (?:services|service) (?:do|does) (?:you|abacus(?: digital)?|your company) (?:offer|provide)\b",
    r"^see (?:all |other |more )?(?:of )?(?:your |our )?services$",
)

_COMPANY_IDENTITY_PHRASES = (
    "who are you",
    "who is abacus",
    "who is abacus digital",
    "what is abacus",
    "what is abacus digital",
    "what is your company",
    "what does abacus do",
    "what does abacus digital do",
    "what does your company do",
    "what do you do",
    "what do you guys do",
    "what kind of company is abacus",
    "what kind of company is abacus digital",
    "tell me about abacus",
    "tell me about abacus digital",
    "tell me about your company",
    "how does abacus help",
    "how can abacus help",
    "how can you help",
    "what can abacus do",
    "what can abacus digital do",
    "what can you do",
    "what does abacus provide",
    "what does abacus digital provide",
)

_MARKET_PATTERNS = (
    r"\b(?:do|does) (?:you|abacus(?: digital)?|your company) (?:work with|serve|help|support) (?:us |american |european |uk )?smbs?\b",
    r"\b(?:do|does) (?:you|abacus(?: digital)?|your company) (?:work with|serve|help|support) (?:clients|customers|businesses|companies) (?:in|across) (?:the )?(?:us|usa|united states|europe|uk)\b",
    r"\b(?:do|does) (?:you|abacus(?: digital)?|your company) (?:work with|serve|help|support) smbs? (?:in|across) (?:the )?(?:us|usa|united states|europe|uk)\b",
    r"\b(?:do|does) (?:you|abacus(?: digital)?|your company) (?:work|operate) (?:in|across) (?:the )?(?:us|usa|united states|europe|uk)\b",
    r"\b(?:are|is) (?:you|abacus(?: digital)?|your company) (?:available|working) (?:in|across) (?:the )?(?:us|usa|united states|europe|uk)\b",
    r"\b(?:what|which) (?:markets|regions|countries) (?:do|does) (?:you|abacus(?: digital)?|your company) (?:serve|work in|operate in)\b",
)

_WORK_EXCLUDE_PATTERN = (
    r"\b(?:do you|can you|could you|will you)\b.{0,30}\b(?:write|writing|create|manage|"
    r"offer|provide|build|design)\b.{0,20}\b(?:blogs?|articles?)\b"
)

_WORK_QUESTION_PATTERNS = (
    r"\b(?:your|ur) (?:past |previous |recent )?(?:work|works|portfolio|projects?|case stud(?:y|ies)|testimonials?|reviews?|references?|success stor(?:y|ies))\b",
    r"\bcase stud(?:y|ies)\b",
    r"\btestimonials?\b",
    r"\bportfolio\b",
    r"\bclient (?:work|reviews?|feedback|stories|projects?)\b",
    r"\bsuccess stor(?:y|ies)\b",
    r"\bexamples? of (?:your|the|abacus(?: digital)?'s) (?:work|projects?|websites?)\b",
    r"\b(?:show|share|send|see|give) (?:me )?(?:some |a few |any )?(?:examples?|samples?|proof|work|projects?|case stud(?:y|ies)|testimonials?)\b",
    r"\b(?:what|which) (?:projects?|work|clients?) (?:have|did) (?:you|abacus(?: digital)?) (?:done|delivered|built|worked on|complete[ds]?)\b",
    r"\b(?:work|projects?) (?:you(?:'ve| have) )?(?:done|delivered|built|completed)\b",
    r"\bwork examples?\b",
    r"\b(?:do|have) (?:you|abacus(?: digital)?) (?:done|got|have) (?:any )?(?:case stud(?:y|ies)|testimonials?|projects?|portfolio)\b",
    r"\bblogs?\b",
    r"\b(?:your|latest|recent) articles?\b",
)


def _matches_any_pattern(text: str, patterns) -> bool:
    return any(re.search(pattern, text) for pattern in patterns)


def is_location_question(message: str) -> bool:
    text = normalize_company_text(message)
    return bool(text) and _matches_any_pattern(text, _LOCATION_PATTERNS)


def is_service_list_question(message: str) -> bool:
    text = normalize_company_text(message)
    if not text or len(text.split()) > 16:
        return False
    return _matches_any_pattern(text, _SERVICE_LIST_PATTERNS)


def is_company_identity_question(message: str) -> bool:
    text = normalize_company_text(message)
    if not text:
        return False
    if any(text == phrase or text.startswith(phrase + " ")
           for phrase in _COMPANY_IDENTITY_PHRASES):
        return True
    return bool(re.search(
        r"^(?:tell me|give me|provide|share) (?:a )?(?:brief )?"
        r"(?:information|info|overview|summary|introduction) about "
        r"(?:abacus(?: digital)?|your company)$",
        text,
    ))


_US = r"(?:this company|your company|you|abacus(?: digital)?)"
_TRUST_CLAUSE_RE = re.compile(r"^why (?:should|would|can) (?:i|we) trust " + _US + r"$")
_BASED_CLAUSE_RE = re.compile(
    r"^where (?:is|are) " + _US + r" (?:based|located|headquartered)$"
)


def trust_answer(with_location: bool = False) -> str:
    """Approved facts only, plus how the visitor can check us."""
    opening = (
        "Abacus Digital is based in Kolkata, India, and works with small and "
        "mid-sized businesses across the US and Europe.\n\n" if with_location else ""
    )
    return opening + (
        "Here's what you can weigh up:\n\n"
        "- We were founded in 2001 as an engineering consultancy\n"
        "- We work alongside your team on shared goals: we build with you, not for you\n"
        "- You can review our published work before committing\n\n"
        "Trust should be earned, so ask us about the specific risk on your mind. "
        "What matters most to you: quality, data security or delivery?"
    )


def compound_identity_location_answer(message: str) -> Optional[str]:
    """One answer when a message asks exactly who we are AND where we are.

    Returns None if any clause asks about something else, so that other
    compound questions still reach grounded RAG.
    """
    clauses = [
        normalize_company_text(part)
        for part in re.split(
            r"[?.!,;]+|\b(?:and|also)\b(?=\s+(?:who|what|where|which|why)\b)",
            message or "",
            flags=re.IGNORECASE,
        )
    ]
    clauses = [c for c in clauses if c]
    asks_identity = asks_location = asks_trust = False
    for clause in clauses:
        if clause in ("hi", "hello", "hey"):
            continue
        if _TRUST_CLAUSE_RE.search(clause):
            asks_trust = True
        elif is_location_question(clause) or _BASED_CLAUSE_RE.search(clause):
            asks_location = True
        elif clause in _COMPANY_IDENTITY_PHRASES:
            asks_identity = True
        else:
            return None
    if asks_trust:
        return trust_answer(with_location=asks_location)
    if not (asks_identity and asks_location):
        return None
    return "I'm Abby, Abacus Digital's AI assistant. " + company_identity_answer()


def is_markets_question(message: str) -> bool:
    text = normalize_company_text(message)
    return bool(text) and _matches_any_pattern(text, _MARKET_PATTERNS)


def is_work_proof_question(message: str) -> bool:
    text = normalize_company_text(message)
    if not text:
        return False
    if re.search(_WORK_EXCLUDE_PATTERN, text):
        return False
    return _matches_any_pattern(text, _WORK_QUESTION_PATTERNS)


# Informational questions about the company that are not covered by a single
# fixed-fact matcher. These still need the grounded RAG path, not intake or a
# sales qualification flow.
_COMPANY_INFO_QUESTION_PATTERNS = (
    r"\b(?:have|did|do|does|are|is|can|could|would|will) (?:you|abacus(?: digital)?|your team|your company|the company|this company)\b.{0,60}\b(?:worked|work|served|serve|helped|help|delivered|deliver|handled|handle|experience|clients|customers|projects|industries|businesses|startups|smbs?)\b",
    r"\b(?:do|have) (?:you|abacus(?: digital)?|your team|your company) (?:have|got) (?:any )?(?:experience|expertise|clients|customers|projects|case studies|testimonials)\b",
    r"\bare (?:you|abacus(?: digital)?|your company|your team) (?:an? )?(?:established|experienced|certified|trusted|reliable|global|international)\b",
    r"\bhow long (?:have|has) (?:you|abacus(?: digital)?|your team|your company) (?:been|existed|operated)\b",
    r"\bhow old (?:are|is) (?:you|abacus(?: digital)?|the company|your company)\b",
    r"\bhow (?:would|does|do|will|can) working with (?:you|abacus|a company like yours|your team)\b",
    r"\bhow (?:do|does|would|will|can) (?:you|abacus(?: digital)?|your team|your company) (?:make sure|ensure|handle|manage|deliver|keep|guarantee|support|deal with|plan|protect|approach|work)\b",
    r"\bwhat happens (?:after|if|when)\b",
    r"\bwhat (?:is|are) your (?:process|approach|support|delivery|timeline|turnaround|terms|policies|policy|warranty|sla|service level|certifications?|security controls?)\b",
    r"\bdo (?:you|abacus(?: digital)?|your team|your company) (?:provide|offer) (?:ongoing|post[- ]launch|after|support|maintenance|dedicated)\b",
    r"\b(?:do|would|will) (?:we|i) (?:get|have|work with) (?:a |an )?(?:dedicated|point of contact|account manager|project manager)\b",
    r"\b(?:do|would|will) you (?:guarantee|promise|commit|assure|sign|offer|use|provide) (?:an? )?(?:nda|non[- ]disclosure|timeline|deadline|sla|uptime|references?|dedicated)\b",
    r"\b(?:what|which) (?:kind of |type of )?(?:clients|customers|companies|businesses|industries) (?:do|have) (?:you|abacus(?: digital)?) (?:work with|worked with|served|serve|helped)\b",
    r"\bhave (?:you|abacus(?: digital)?) (?:worked|helped|served|done business) with\b",
    r"\b(?:do|have) (?:you|abacus(?: digital)?) (?:work|worked) with\b.{0,50}\b(?:before|previously|in the past|already)\b",
    r"\b(?:where|how) (?:do|does) (?:you|abacus(?: digital)?|your team|your company) (?:operate|work|deliver|collaborate)\b",
        # Trust questions
    r"\bwhy should (?:i|we) trust (?:abacus(?: digital)?|you|your (?:company|team))\b",
    r"\bcan (?:you|abacus(?: digital)?) guarantee\b",
    r"\bcan (?:we|i|you) sign (?:an? )?(?:nda|non disclosure)\b",
    r"\b(?:do|can) (?:you|abacus(?: digital)?) (?:provide|offer) (?:24 7|round the clock)\b",
    r"\bcan we trust (?:abacus(?: digital)?|you|your company)\b",
    r"\bis (?:our|my|customer|client|business) data (?:safe|secure|private|protected) with (?:abacus(?: digital)?|you)\b",
    # Data security reassurance
    r"\bis (?:our|my|customer|client|business )?data (?:safe|secure|private|protected) with (?:abacus(?: digital)?|you)\b",
    '\\bwhy should i choose (?:abacus(?: digital)?|you)\\b',
    '\\bwhy choose (?:abacus(?: digital)?|you)\\b',
    '\\bwhat makes (?:abacus(?: digital)?|you) different\\b',
    '\\bwhat sets (?:abacus(?: digital)?|you) apart\\b',
    '\\bwhat makes (?:abacus(?: digital)?|you) unique\\b',
    '\\bwhy should we work with (?:abacus(?: digital)?|you)\\b',
    '\\bwhat are (?:your|abacus(?: digital)?s) differentiators\\b',
)


def is_results_guarantee_question(message: str) -> bool:
    text = normalize_company_text(message)
    return bool(re.search(
        r"^(?:do|can|will|would) (?:you|abacus(?: digital)?) (?:guarantee|promise)\b"
        r".{0,40}\b(?:results?|growth|revenue|sales|leads|rankings?|roi|success)\b",
        text,
    ))


def results_guarantee_answer() -> str:
    return (
        "We don't want to promise specific results without first understanding "
        "your business, goals, and project. Our team can discuss your objectives, "
        "the approach we'd recommend, and what outcomes may realistically be "
        "achievable. You can reach us through our contact page: "
        + COMPANY_BASE_URL + "/contact"
    )


# Single source for manufacturing claims. Capabilities, not past client work.
MANUFACTURING_KNOWLEDGE = """MANUFACTURING (approved capability information)
Manufacturing is a priority target sector. Abacus is a technology and digital growth partner, not only a web or marketing agency. These are capabilities, not proof of past manufacturing projects or deployments.
- Engineering Services: reverse engineering, product recreation and design changes, 3D modeling, manufacturing-ready drawings, mechanical and machinery design, structural/FEA, CFD, thermal and stress analysis, civil and process plant design, optimization.
- Web Design & Development: B2B sites, technical product pages and catalogs, SEO, RFQ paths, CRM/ERP integration, lead tracking.
- Lead Generation & Performance Marketing: decision-maker targeting, search and paid campaigns, lead qualification, follow-up, conversion optimization.
- AI & Automation (possible uses): document processing, organizing technical documentation, inquiry handling, sales follow-up, reducing manual work.
- Software & Digital Business Transformation: custom tools, portals, API/CRM/ERP integration, modernization.
- Cybersecurity: network, endpoint and cloud security, risk assessments, access management, monitoring.
- Brand Identity: industrial positioning and messaging.
- Social Media: showcasing engineering expertise; no consumer influencer tactics.
Recommend only what fits the visitor's goal. Never claim manufacturing clients, case studies, results, certifications, SLAs, prices or timelines."""

_MANUFACTURING_RE = re.compile(
    r"\b(?:manufactur\w*|reverse engineer\w*|3d model\w*|cfd|fea|finite element|"
    r"machinery|mechanical design|technical drawings?)\b",
    re.IGNORECASE,
)


def mentions_manufacturing(text: str) -> bool:
    return bool(_MANUFACTURING_RE.search(text or ""))


def manufacturing_answer(message: str) -> Optional[str]:
    """Fixed answers for manufacturing experience and capability questions."""
    text = normalize_company_text(message)
    if "manufactur" not in text or re.search(r"\b(?:show|see|share|send)\b", text):
        return None
    if re.search(
        r"\b(?:have|did|do) (?:you|abacus(?: digital)?)\b.*\b(?:worked|experience|"
        r"clients?|case stud\w+|projects?|served)\b", text,
    ):
        return (
            "Manufacturing is an important target sector for Abacus Digital. Our "
            "Engineering Services include reverse engineering, 3D modeling, mechanical "
            "design, manufacturing-ready drawings, and structural and flow analysis. We "
            "also offer website development, B2B lead generation, AI and automation, "
            "software integration, and cybersecurity.\n\nI can't confirm specific past "
            "manufacturing client engagements from our published information. Are you "
            "mainly looking to improve engineering capability, win more customers, or "
            "modernize operations?"
        )
    if re.search(
        r"\bwhat (?:can|could) (?:you|abacus(?: digital)?) do for\b|"
        r"^(?:do|can) (?:you|abacus(?: digital)?) (?:work with|serve|help|support)\b", text,
    ):
        return (
            "Yes, manufacturing is a priority sector for us, and we can potentially "
            "help in three connected areas:\n\n- Engineering: reverse engineering, 3D "
            "modeling, mechanical design and technical analysis.\n- Growth: presenting "
            "your capabilities online, improving search visibility and attracting B2B "
            "inquiries.\n- Operations: AI, automation, software integration and "
            "cybersecurity.\n\nWhich matters most right now: engineering challenges, new "
            "customers, or internal operations?"
        )
    return None


def manufacturing_sales_answer() -> str:
    return (
        "To grow sales as a manufacturer, I'd check three things first: how easily "
        "buyers can find you, how clearly your website shows your capabilities, and "
        "how well interested visitors turn into quote requests. We can support this "
        "with B2B lead generation, search-focused web development and lead follow-up. "
        "Who do you mainly sell to: OEMs, distributors, procurement teams or end users?"
    )


_PAST_WORK_CLAIM_RE = re.compile(
    r"\b(?:we(?:'ve| have|\u2019ve)? (?:successfully )?(?:worked with|helped|served|delivered for|built for)|"
    r"our clients (?:include|have))\b",
    re.IGNORECASE,
)


def strip_past_work_claims(text: str) -> str:
    """Drop sentences asserting client work we have no evidence for."""
    if not _PAST_WORK_CLAIM_RE.search(text or ""):
        return text
    kept = [s for s in re.split(r"(?<=[.!?])\s+", text) if not _PAST_WORK_CLAIM_RE.search(s)]
    return " ".join(
        ["I can't confirm specific past client work from our published information."] + kept
    )


def policy_answer(message: str) -> Optional[str]:
    """Confident, answer-first replies that state only approved facts."""
    text = normalize_company_text(message)
    contact = "[our team](" + COMPANY_BASE_URL + "/contact)"
    if re.search(
        r"\bestablished company\b|\bhow long have you\b|"
        r"\bwhen (?:were|was) (?:you|abacus(?: digital)?) founded\b|"
        r"\bhow long (?:has abacus|have you) been (?:operating|in business)\b",
        text,
    ):
        return (
            "Yes. Abacus Digital was founded in 2001 as an engineering consultancy "
            "serving US clients. We're headquartered in Kolkata, India, and work "
            "with small and mid-sized businesses across the US and Europe. Over "
            "the years, we've expanded into digital growth and technology services, "
            "including web, AI, automation, and cybersecurity."
        )
    about = re.search(
        r"^(?:and )?(?:what|how) about (software|technology|tech|construction|logistics)\b", text
    )
    if about:
        return (
            "Yes, we can support " + about.group(1) + " businesses:\n\n"
            "- Growth: web development and B2B lead generation\n"
            "- Operations: AI, automation and software integration\n"
            "- Protection: cybersecurity\n\n"
            "I can't confirm specific past client work in that sector. What are you "
            "hoping to improve?"
        )
    # Keep formal NDA questions distinct from general confidentiality questions.
    # This describes prudent steps, not an asserted Abacus policy.
    if re.search(r"\b(?:nda|non disclosure agreement)\b", text):
        return (
            "An NDA is the formal agreement that puts confidentiality obligations "
            "in writing. Before sharing sensitive drawings, specifications or data, "
            "ask our team to confirm whether an NDA can be agreed for your engagement "
            "and review the terms first: " + contact + "."
        )
    if re.search(
        r"\bconfidential\w*\b|\bkeep (?:it|my|our|the) "
        r"(?:information|data|drawings|details) private\b", text
    ):
        return (
            "For confidential material, clarify the handling terms before you share it: "
            "what information is covered, who may access it, how it will be stored, "
            "and whether it must be returned or deleted. I can't confirm a standard "
            "confidentiality policy here, so please agree the details with " + contact + "."
        )
    if re.search(
        r"\bafter (?:a |the )?(?:project|delivery|launch)\b|"
        r"\bongoing support\b|\bstops working\b|"
        r"\bmaintenance after (?:the )?project\b|\bwhat happens after (?:a )?project\b",
        text,
    ):
        return (
            "Yes, post-project support can be discussed and agreed as part of the "
            "engagement. The exact coverage, duration, response times, and maintenance "
            "arrangement depend on the project and should be written into the scope. "
            "We don't have a published standard support policy to quote here, so our "
            "team should confirm the terms before work begins: " + contact + "."
        )
    if re.search(r"\bon time\b|\baccording to plan\b", text):
        return (
            "Clear scope and early visibility are what keep a project on track. "
            "We'd agree these with you:\n\n- Milestones and what each delivers\n"
            "- Who reviews progress, and how often\n"
            "- How changes and delays are raised and re-planned\n\n"
            "I can't promise dates before scoping. Is there a deadline you're working to?"
        )
    if re.search(r"\bhow do you (?:\w+ )?charge\b|\bhourly rates?\b|\bfixed price\b", text):
        return (
            "Cost follows scope: what needs building, what it connects to and how "
            "much support you need.\n\nI can't confirm whether your project would be "
            "fixed-price or hourly, so ask for the pricing basis in writing with your "
            "proposal. What are you looking to have done?"
        )
    if re.search(
        r"\bpoint of contact\b|\baccount manager\b|"
        r"\bhow would working with (?:you|abacus(?: digital)?)(?: actually)?(?: work| look)\b|"
        r"\bwhat would working with (?:you|abacus(?: digital)?)(?: involve| look like)\b",
        text,
    ):
        return (
            "We're based in Kolkata and work with US clients remotely, alongside your "
            "team.\n\n- First, we understand your goals and challenges\n"
            "- Then we scope the work and set measurable goals together\n"
            "- From there we stay accountable to those goals\n\n"
            "I can't confirm a standard point-of-contact setup, so agree it at scoping. "
            "What would you want help with first?"
        )
    return None


def is_company_differentiation_question(message: str) -> bool:
    text = normalize_company_text(message)
    return bool(re.search(
        r"\b(?:what makes (?:abacus(?: digital)?|you) different|"
        r"what sets (?:abacus(?: digital)?|you) apart|"
        r"what makes (?:abacus(?: digital)?|you) unique|"
        r"why should (?:i|we) choose (?:abacus(?: digital)?|you)|"
        r"why (?:should )?(?:i|we) choose (?:abacus(?: digital)?|you)|"
        r"why (?:i|we) should choose (?:abacus(?: digital)?|you)|"
        r"why should (?:i|we) work with (?:abacus(?: digital)?|you)|"
        r"why work with (?:abacus(?: digital)?|you)|"
        r"what are (?:your|abacus(?: digital)?s) differentiators)\b",
        text,
    ))


def company_differentiation_answer() -> str:
    return (
        "We build with you, not for you. Three things set that apart:\n\n"
        "- **Engineering roots:** founded in 2001 as an engineering consultancy\n"
        "- **One partner:** web, lead generation, AI and automation, software, "
        "cybersecurity and engineering services together\n"
        "- **Shared goals:** we work alongside your team and stay accountable over "
        "months, instead of handing over a one-off asset\n\n"
        "What are you trying to improve? I can show you where we'd start."
    )


def is_company_information_question(message: str) -> bool:
    """True for general informational questions about Abacus or how we work."""
    text = normalize_company_text(message)
    if not text or len(text.split()) < 3:
        return False
    if re.search(r"\b(?:i|we) (?:need|want|would like|'m looking|are looking)\b", text):
        return False
    return _matches_any_pattern(text, _COMPANY_INFO_QUESTION_PATTERNS)