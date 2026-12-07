"""Préparer le HTML avec BeautifulSoup, puis le convertir avec Markdownify.

Aucune heuristique de longueur ou de densité : conserver les petites rubriques.
Les règles Avada sont limitées aux métadonnées cachées et cartes observées.
TODO : calibrer les autres gabarits sur un échantillon plus large du site.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import re
import unicodedata
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup, Comment, Tag
from markdownify import MarkdownConverter


def spaces(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def canonical_url(url: str) -> str:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("URL HTTP(S) absolue sans identifiants attendue")
    return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path or "/", parsed.query, ""))


@dataclass(frozen=True)
class PreparedPage:
    html: str
    footer_html: str
    title: str
    links: tuple[tuple[str, str], ...]
    extraction: str


@dataclass(frozen=True)
class Document:
    url: str
    title: str
    content: str
    links: tuple[tuple[str, str], ...]
    extraction: str
    retrieved_at: str
    footer: str = ""

    @property
    def id(self) -> str:
        return "doc_" + sha256((self.url + "\0" + self.content).encode()).hexdigest()[:16]

    @property
    def content_hash(self) -> str:
        return sha256(self.content.encode()).hexdigest()

    def to_dict(self) -> dict:
        return {"id": self.id, "content_hash": self.content_hash, **asdict(self)}


def outermost(tags: list[Tag]) -> list[Tag]:
    selected = {id(tag) for tag in tags}
    return [tag for tag in tags if not any(id(parent) in selected for parent in tag.parents)]


def card_label(anchor: Tag) -> None:
    """Transformer une ancre de fond Avada en lien dans son libellé visible.

    Ne pas associer une carte ambiguë à un texte arbitraire : dans ce cas,
    conserver plus bas l'URL comme libellé de secours.
    """
    if "fusion-column-anchor" not in anchor.get("class", []):
        return
    card = anchor.find_parent(class_="fusion-layout-column")
    if card is None or len(card.select("a.fusion-column-anchor")) != 1:
        return
    labels = [tag for tag in card.select("h1, h2, h3, h4, h5, h6, p")
              if tag.get_text(strip=True) and not tag.find("a")]
    if len(labels) != 1:
        return
    label = labels[0]
    text = spaces(label.get_text(" ", strip=True))
    anchor.extract()
    label.clear()
    anchor.clear()
    anchor.append(text)
    label.append(anchor)


def remove_redundant_empty_links(anchors: list[Tag]) -> None:
    """Éviter de matérialiser un libellé accessible déjà représenté localement.

    Seules les ancres vides sont concernées, jamais le texte existant. Exiger
    le même lien libellé et aucun autre texte dans le parent immédiat ; un
    simple titre identique ailleurs dans la page ne suffit pas.
    """
    parents: dict[int, tuple[str, set[tuple[str, str]]]] = {}
    for anchor in anchors:
        if anchor.get_text(strip=True) or not anchor.has_attr("href"):
            continue
        label = spaces(str(anchor.get("aria-label") or anchor.get("title") or ""))
        parent = anchor.parent
        if not label or parent is None:
            continue
        key = id(parent)
        if key not in parents:
            parents[key] = (
                spaces(parent.get_text(" ", strip=True)),
                {(str(link["href"]), spaces(link.get_text(" ", strip=True)))
                 for link in parent.find_all("a", href=True) if link.get_text(strip=True)},
            )
        text, links = parents[key]
        if text == label and (str(anchor["href"]), label) in links:
            anchor.decompose()


def prepare_html(html: str, url: str) -> PreparedPage:
    """Nettoyer et sélectionner le DOM avant toute conversion en Markdown."""
    url = canonical_url(url)
    soup = BeautifulSoup(unicodedata.normalize("NFC", html), "html.parser")
    # La conversion est récursive ; contrôler une profondeur réellement bornée.
    stack: list[tuple[Tag, int]] = [(soup, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > 128:
            raise ValueError("HTML trop profondément imbriqué")
        stack.extend((child, depth + 1) for child in node.children if isinstance(child, Tag))

    title_hint = soup.select_one(".entry-title.rich-snippet-hidden")
    title = spaces(title_hint.get_text(" ", strip=True)) if title_hint else ""
    if not title and soup.title:
        title = spaces(soup.title.get_text(" ", strip=True))
    base = soup.find("base", href=True)
    base_url = urljoin(url, str(base["href"]).strip()) if base else url
    if urlsplit(base_url).scheme not in {"http", "https"}:
        base_url = url

    for comment in list(soup.find_all(string=lambda value: isinstance(value, Comment))):
        comment.extract()
    for tag in list(soup.find_all(True)):
        if tag.parent is None: # Descendant d'un élément déjà supprimé.
            continue
        style = re.sub(r"\s+", "", str(tag.get("style", "")).casefold())
        if (tag.name in {"script", "style", "noscript", "template", "svg", "iframe", "head", "textarea"}
                or tag.has_attr("hidden") or str(tag.get("aria-hidden", "")).casefold() == "true"
                or "display:none" in style or "visibility:hidden" in style
                or {"rich-snippet-hidden", "sr-only", "visually-hidden", "screen-reader-text"}.intersection(tag.get("class", []))
                or tag.get("id") in {"cookie-banner", "cookie-consent", "onetrust-banner-sdk"}):
            tag.decompose()

    for tag in list(soup.find_all(["img", "input", "button"])):
        if tag.name == "img":
            tag.replace_with(spaces(str(tag.get("alt", ""))))
        elif tag.name == "input":
            if str(tag.get("type", "")).casefold() in {"button", "submit", "reset"} and tag.get("value"):
                label = soup.new_tag("p")
                label.string = spaces(str(tag["value"]))
                tag.replace_with(label)
            else:
                tag.decompose()
        else:
            if not tag.get_text(strip=True):
                tag.string = spaces(str(tag.get("aria-label", "")))
            tag.name = "p" # Garder le texte, retirer le contrôle et son action.

    # Réparer les ancres avant de retirer les attributs de présentation du thème.
    for anchor in list(soup.find_all("a")):
        if not anchor.get_text(strip=True):
            card_label(anchor)
        href = str(anchor.get("href", "")).strip()
        target = urljoin(base_url, href)
        if href and urlsplit(target).scheme in {"http", "https", "mailto", "tel"}:
            anchor["href"] = quote(target, safe=":/?#[]@!$&'*+,;=%")
        else:
            anchor.unwrap()

    remove_redundant_empty_links(list(soup.find_all("a")))
    for anchor in soup.find_all("a", href=True):
        if not anchor.get_text(strip=True):
            anchor.string = spaces(str(anchor.get("aria-label") or anchor.get("title") or anchor["href"]))

    # Les footers internes sont détachés aussi : ils seront ajoutés une seule fois.
    footers = outermost(soup.select("footer, [role='contentinfo'], .fusion-footer"))
    footer_root = soup.new_tag("section")
    for footer in footers:
        footer_root.append(footer.extract())
    mains = outermost(soup.select("main, [role='main']"))
    root = soup.new_tag("section")
    if mains:
        extraction = "main"
        for main in mains:
            root.append(main.extract())
    else:
        extraction = "body_fallback"
        body = soup.body or soup
        for tag in list(body.select("nav, [role='navigation'], header")):
            if tag.parent is not None and tag.find_parent("article") is None:
                tag.decompose()
        for child in list(body.contents):
            root.append(child.extract())

    heading = root.find("h1")
    if heading:
        title = spaces(heading.get_text(" ", strip=True))
    elif title and root.get_text(strip=True):
        heading = soup.new_tag("h1")
        heading.string = title
        root.insert(0, heading)

    links: dict[str, str] = {}
    for region in (root, footer_root):
        for anchor in region.find_all("a", href=True):
            links[str(anchor["href"])] = spaces(anchor.get_text(" ", strip=True))
            if isinstance(anchor.next_sibling, Tag) and anchor.next_sibling.name == "a":
                anchor.insert_after(" ")
        # Conserver les balises sémantiques et les seuls attributs utiles au rendu.
        for tag in region.find_all(True):
            tag.attrs = {name: value for name, value in tag.attrs.items()
                         if name in {"href", "colspan", "rowspan", "start"}}
    return PreparedPage(str(root), str(footer_root), title or url, tuple(links.items()), extraction)


def extract_page(html: str, url: str, *, retrieved_at: str = "", max_chars: int | None = None) -> Document:
    url = canonical_url(url)
    prepared = prepare_html(html, url)
    converter = MarkdownConverter(heading_style="ATX", autolinks=False, bullets="-", escape_misc=False)
    content = converter.convert(prepared.html).strip()
    footer = converter.convert(prepared.footer_html).strip()
    if footer:
        content = "\n\n".join(part for part in (content, "## Informations complémentaires (pied de page)", footer) if part)
    if not content:
        raise ValueError("Aucun contenu exploitable après extraction")
    if max_chars is not None and len(content) > max_chars:
        raise ValueError("Document trop long : refus explicite plutôt que troncature silencieuse")
    return Document(url, prepared.title, content, prepared.links, prepared.extraction, retrieved_at, footer)
