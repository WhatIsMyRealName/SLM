"""Préparer le HTML avec BeautifulSoup, puis le convertir avec Markdownify.

Aucune heuristique de longueur ou de densité : conserver les petites rubriques.
Les indices de présentation complètent les balises sémantiques sans rendu CSS.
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
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None:
        raise ValueError("URL HTTP(S) absolue sans identifiants attendue")
    return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path or "/", parsed.query, ""))


def resolve_link(base: str, href: str) -> str:
    """Un lien HTML mal formé ne doit pas faire perdre la page entière."""
    try:
        target = urljoin(base, href)
        parsed = urlsplit(target)
        if parsed.scheme in {"http", "https"}:
            if not parsed.hostname or parsed.username is not None:
                return ""
            _ = parsed.port  # Valide le port éventuel.
        return target
    except ValueError:
        return ""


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


HEADINGS = ("h1", "h2", "h3", "h4", "h5", "h6")


def clean_typography(root: Tag) -> None:
    for text in root.find_all(string=re.compile("\u200b")):
        if not text.find_parent(["pre", "code"]):
            text.replace_with(text.replace("\u200b", ""))
    changed: dict[int, Tag] = {}
    for bold in root.find_all(["strong", "b"]):
        if bold.find_parent(["pre", "code"]):
            continue
        previous = bold.previous_sibling
        if isinstance(previous, Tag) and previous.name in {"strong", "b"}:
            previous.extend(list(bold.contents))
            bold.decompose()
            bold = previous
        text = bold.get_text()
        before, after = bold.previous_sibling, bold.next_sibling
        if ((isinstance(before, str) and before[-1:].isalpha() and text[:1].isalpha())
                or (isinstance(after, str) and after[:1].isalpha() and text[-1:].isalpha())):
            parent = bold.parent
            bold.unwrap()
            if parent:
                changed[id(parent)] = parent
    for parent in changed.values():
        parent.smooth()



def infer_sections(root: Tag) -> None:
    """Comparer uniquement des tailles explicites de même unité dans la page."""
    sizes: dict[str, set[float]] = {}
    groups: dict[tuple[str, float, str], list[Tag]] = {}
    for paragraph in root.find_all("p"):
        parent = paragraph.parent
        if parent is None:
            continue
        style = str(paragraph.get("style", ""))
        if "font-size" not in style.lower() and parent.get("style") and parent.find(True) is paragraph:
            style = str(parent.get("style", ""))
        props = {key.lower(): value.strip().lower() for key, value in re.findall(
            r"(?:^|;)\s*(?:--[\w-]+-)?(font-size|font-weight)\s*:\s*([^;]+)", style, re.I)}
        match = re.fullmatch(r"(\d+(?:\.\d+)?)(px|rem|em|pt|%)", props.get("font-size", ""))
        if not match:
            continue
        size, unit = float(match[1]), match[2]
        text = paragraph.get_text(strip=True)
        sizes.setdefault(unit, set()).add(size)
        weight = props.get("font-weight", "")
        if (weight not in {"bold", "bolder", "600", "700", "800", "900"}
                or paragraph.find(["a", "br"]) or paragraph.find_parent(["a", "li", "form", "article"])
                or not text or text.endswith((".", ";", "!"))):
            continue
        row = paragraph.find_parent(class_="fusion-builder-row")
        if row and len(row.select("a.fusion-column-anchor[href]", limit=2)) == 2:
            paragraph.name = "h2"
            continue
        groups.setdefault((unit, size, weight), []).append(paragraph)
    inferred: set[int] = set()
    for (unit, size, _), group in groups.items():
        if len(group) > 1 and len(sizes[unit]) > 1 and size == max(sizes[unit]):
            for paragraph in group:
                paragraph.name = "h2"
                inferred.add(id(paragraph))
    if inferred:
        in_section = False
        for heading in root.find_all(["h1", "h2"]):
            if in_section and heading.name == "h2" and heading.find_parent("article") and heading.find("a"):
                heading.name = "h3"
            else:
                in_section = id(heading) in inferred


def link_heading(heading: Tag, anchor: Tag) -> None:
    for child in list(heading.contents):
        anchor.append(child)
    heading.append(anchor)


def link_cards(root: Tag) -> None:
    """Ne déplacer une cible que si son titre est identifié sans ambiguïté."""
    seen: set[str] = set()
    for article in root.find_all("article"):
        if article.parent is None or article.find("article"):
            continue
        headings = article.find_all(HEADINGS)
        if len(headings) == 1:
            heading = headings[0]
            key = heading.get("id")
            targets = [a for a in article.find_all("a", href=True)
                       if key and a.get("aria-labelledby") == key and not a.get_text(strip=True)]
            if (len(targets) == 1 and heading.get_text(strip=True)
                    and not heading.find("a") and not heading.find_parent("a")):
                anchor = targets[0].extract()
                anchor.clear()
                link_heading(heading, anchor)
        # Une vignette de survol peut répéter le lien du titre du même article.
        for overlay in article.select(".fusion-rollover-title"):
            link = overlay.find("a", href=True)
            if link and any(other is not overlay and other.parent and other.find("a", href=link["href"])
                            and spaces(other.get_text()) == spaces(overlay.get_text())
                            for other in headings):
                overlay.decompose()
        if any(h.parent and h.find("a", href=True) for h in headings):
            fingerprint = sha256(str(article).encode()).hexdigest()
            if fingerprint in seen:
                article.decompose()
            else:
                seen.add(fingerprint)


def extra_links(soup: BeautifulSoup) -> list[Tag]:
    """Collecter les boutons textuels de l’en-tête hors menus et formulaires."""
    return [a for a in soup.select("header a[href], [role=banner] a[href], .fusion-tb-header a[href]")
            if a.get_text(strip=True) and not a.find_parent(["nav", "form", "article", "main"])
            and not a.find_parent(role=["navigation", "main"])
            and (a.get("role") == "button" or any("button" in c.split("-") or c == "btn"
                                                 for c in a.get("class", [])))]


def remove_simulator_results(soup: BeautifulSoup, url: str, base_url: str) -> None:
    """Les scénarios de réponse du simulateur Crous sont tous présents avant saisie."""
    fragments: set[str] = set()
    titles: set[str] = set()
    for section in soup.select('form.simulateur_bourse__form section[data-section="result"]:not(.active)'):
        if section.get("id"):
            fragments.add(str(section["id"]))
        fragments.update(str(tag["id"]) for tag in section.select("[id]"))
        titles.update(spaces(h.get_text(" ")) for h in section.find_all(HEADINGS))
        # Les ressources des différents scénarios restent consultables sans afficher un verdict.
        links = soup.new_tag("ul")
        seen: set[str] = set()
        for a in section.select("a[href]"):
            href = str(a["href"]).strip()
            if href and not href.startswith("#") and href not in seen and a.get_text(strip=True):
                seen.add(href)
                item = soup.new_tag("li")
                item.append(a.extract())
                links.append(item)
        if links.contents:
            section.insert_before(links)
        section.decompose()
    if fragments or titles:
        for anchor in soup.select("a[href]"):
            target = urlsplit(resolve_link(base_url, str(anchor["href"])))
            if not target.fragment or target._replace(fragment="").geturl() != url:
                continue
            if target.fragment in fragments or (anchor.find_parent(class_="anchors")
                                                and spaces(anchor.get_text(" ")) in titles):
                item = anchor.parent
                anchor.decompose()
                if item and item.name == "li" and not item.find(True) and not item.get_text(strip=True):
                    item.decompose()


def replace_frames(soup: BeautifulSoup, base_url: str) -> None:
    """Garder un lien vers les lecteurs et cartes reconnus sans charger leur contenu."""
    for frame in outermost(soup.find_all("iframe")):
        src = str(frame.get("src", "")).strip()
        if not src or src == "about:blank":
            src = str(frame.get("data-src", "")).strip()
        target = resolve_link(base_url, src)
        parsed = urlsplit(target)
        host = parsed.hostname
        video = (
            host in {"youtube.com", "www.youtube.com", "www.youtube-nocookie.com"}
            and parsed.path.startswith("/embed/")
        ) or (host == "player.vimeo.com" and parsed.path.startswith("/video/"))
        is_map = (
            host == "data.enseignementsup-recherche.gouv.fr"
            and re.fullmatch(r"/explore/embed/dataset/[^/]+/map/?", parsed.path) is not None
        ) or (host == "umap.openstreetmap.fr" and parsed.path.startswith("/fr/map/"))
        label = spaces(str(frame.get("title") or frame.get("aria-label") or ""))
        if (not src or parsed.scheme not in {"http", "https"} or parsed.username is not None
                or not (video and label or is_map)):
            frame.decompose()
            continue
        parent = frame.parent
        if parent and any(resolve_link(base_url, str(a["href"])) == target for a in parent.select("a[href]")):
            frame.decompose()
            continue
        link = soup.new_tag("a", href=target)
        link.string = label or "Carte interactive"
        frame.replace_with(link)


def table_headers(root: Tag) -> None:
    """Reconnaître les colonnes décalées et les années du barème d’alternance."""
    for table in root.find_all("table"):
        row = table.find("tr")
        if not row or table.find(["thead", "table"]):
            continue
        cells = row.find_all(["td", "th"], recursive=False)
        if len(cells) < 2 or cells[0].name != "td":
            continue
        if (not cells[0].get_text(strip=True)
                and all(c.name == "th" and c.get("scope") == "col" for c in cells[1:])):
            cells[0].name = "th"
        elif (len(cells) >= 3 and all(c.name == "td" for c in cells)
              and all(re.fullmatch(r"\d+(?:re|er|e) année", spaces(c.get_text())) for c in cells[1:])):
            for cell in cells:
                cell.name = "th"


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
    base_url = resolve_link(url, str(base["href"]).strip()) if base else url
    if urlsplit(base_url).scheme not in {"http", "https"}:
        base_url = url

    for comment in list(soup.find_all(string=lambda value: isinstance(value, Comment))):
        comment.extract()
    for tag in list(soup.find_all(True)):
        if tag.parent is None: # Descendant d'un élément déjà supprimé.
            continue
        style = re.sub(r"\s+", "", str(tag.get("style", "")).casefold())
        if (tag.name in {"script", "style", "noscript", "template", "svg", "head", "textarea"}
                or tag.has_attr("hidden") or str(tag.get("aria-hidden", "")).casefold() == "true"
                or "display:none" in style or "visibility:hidden" in style
                or {"rich-snippet-hidden", "sr-only", "visually-hidden", "screen-reader-text"}.intersection(tag.get("class", []))
                or tag.get("id") in {"cookie-banner", "cookie-consent", "onetrust-banner-sdk"}):
            tag.decompose()

    remove_simulator_results(soup, url, base_url)
    replace_frames(soup, base_url)
    for group in soup.select("select optgroup[label]"):
        group.string = f"{group['label']} — {spaces(group.get_text(' '))}"
        group.name = "p"
    for option in soup.select("select option"):
        option.insert_after(" ")
    for menu in soup.select("nav.summary"):
        body = menu.find_next_sibling()
        if not body or menu.find(["a", "ul", "ol"]) or "wysiwyg" not in body.get("class", []):
            continue
        # Le site crée les fragments en JavaScript. Ne pas inventer de destinations.
        summary = soup.new_tag("ul")
        for heading in body.select("h2.highlighted-title"):
            item = soup.new_tag("li")
            item.string = spaces(heading.get_text())
            summary.append(item)
        if summary.contents:
            menu.append(summary)
    for separator in soup.select(".crous_name > .sep:empty"):
        separator.replace_with(" ")
    for block in soup.select(".block-node-footer-info > h2"):
        if spaces(block.get_text()) == "Node Footer Info":
            block.decompose()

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
        target = resolve_link(base_url, href)
        if href and urlsplit(target).scheme in {"http", "https", "mailto", "tel"}:
            anchor["href"] = quote(target, safe=":/?#[]@!$&'*+,;=%")
        else:
            anchor.unwrap()

    for anchor in soup.find_all("a", href=True):
        if not anchor.contents or (len(anchor.contents) == 1 and isinstance(anchor.contents[0], str)):
            continue
        headings = anchor.find_all(HEADINGS, limit=2)
        if not headings:
            labels = anchor.find_all("div", class_="restaurant_title", recursive=False)
            if len(labels) == 1:
                headings = labels
                for field in anchor.find_all("span", recursive=False):
                    field.insert_before(" ")
        if len(headings) == 1 and headings[0].get_text(strip=True) and not headings[0].find("a"):
            heading = headings[0]
            link = soup.new_tag("a", href=anchor["href"])
            link_heading(heading, link)
            anchor.unwrap()

    quick = [a.extract() for a in extra_links(soup)]
    remove_redundant_empty_links(list(soup.find_all("a")))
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

    # Un sélecteur explicitement contournable reste consultable après le contenu.
    for skip in root.select("a.skip-content[href]"):
        block = skip.find_next_sibling()
        end = block.find_next_sibling() if block else None
        target = urlsplit(str(skip["href"]))
        if (end and target.fragment and end.get("id") == target.fragment
                and target._replace(fragment="").geturl() == url and block.find("ul")
                and not block.find([*HEADINGS, "article", "form", "table"])):
            root.append(block.extract())
            skip.decompose()

    # Conserver la navigation de campus après l'article.
    for menu in outermost(root.select(".ulille-menuleft")):
        root.append(menu.extract())

    clean_typography(root)
    clean_typography(footer_root)
    if title_hint and not root.find("h1"):
        # Le titre Avada masqué perd parfois les accents du libellé visible.
        def title_key(label: str) -> str:
            return "".join(c for c in unicodedata.normalize("NFD", label.casefold()) if not unicodedata.combining(c))

        key = title_key(title)
        for paragraph in root.select(".fusion-text > p"):
            text = spaces(paragraph.get_text())
            if (text and not paragraph.find(["a", "br"]) and not paragraph.find_parent("a")
                    and title_key(text) == key):
                title = text
                paragraph.decompose()
                break
    table_headers(root)
    link_cards(root)
    infer_sections(root)
    # Certains CMS affichent le nom machine du bloc comme un intertitre.
    for heading in root.find_all(HEADINGS):
        parent = heading.parent
        if parent and heading.name != "h1" and "block" in parent.get("class", []):
            slug = "-".join(heading.get_text().lower().split())
            if slug and f"block-{slug}" in parent.get("class", []):
                heading.name = "p"
    for h1 in root.find_all("h1"):
        if h1.find_parent(["form", "aside", "nav", "dialog"]) or h1.find_parent(role=["dialog", "form"]):
            h1.name = "h2"
    heading = root.find("h1")
    if heading:
        title = spaces(heading.get_text(" ", strip=True))
    elif title and root.get_text(strip=True):
        heading = soup.new_tag("h1")
        heading.string = title
        root.insert(0, heading)

    destinations = {a["href"] for a in root.find_all("a", href=True)}
    destinations.add(url)
    shortcuts = soup.new_tag("ul")
    for a in quick:
        if a["href"] not in destinations:
            destinations.add(a["href"])
            item = soup.new_tag("li")
            item.append(a)
            shortcuts.append(item)
    if shortcuts.contents:
        label = soup.new_tag("h2")
        label.string = "Accès rapides"
        root.extend([label, shortcuts])

    links: dict[str, str] = {}
    for region in (root, footer_root):
        for anchor in region.find_all("a", href=True):
            if not anchor.get_text(strip=True):
                anchor.string = spaces(str(anchor.get("aria-label") or anchor.get("title") or anchor["href"]))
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
    converter = MarkdownConverter(heading_style="ATX", autolinks=True, bullets="-", escape_misc=False)
    content = converter.convert(prepared.html).strip()
    footer = converter.convert(prepared.footer_html).strip()
    if footer:
        content = "\n\n".join(part for part in (content, "## Informations complémentaires (pied de page)", footer) if part)
    if not content:
        raise ValueError("Aucun contenu exploitable après extraction")
    if max_chars is not None and len(content) > max_chars:
        raise ValueError("Document trop long : refus explicite plutôt que troncature silencieuse")
    return Document(url, prepared.title, content, prepared.links, prepared.extraction, retrieved_at, footer)
