"""Régressions du nettoyage HTML avant conversion en Markdown."""

import unittest

from scrapping.pages import extract_page, prepare_html


URL = "https://example.org/"


class HtmlPreparationTests(unittest.TestCase):
    def test_screen_reader_only_elements_are_removed_before_link_labels(self):
        for css_class in ("sr-only", "visually-hidden", "screen-reader-text"):
            with self.subTest(css_class=css_class):
                page = extract_page(f'''<main><p>Services</p></main><footer>
                    <a href="/campus">Campus<span class="extra {css_class}">
                    Ancien libellé<span> imbriqué</span></span></a>
                    <span class="{css_class}"><a href="/invisible">Autre lien</a></span>
                    </footer>''', URL)
                self.assertIn("[Campus](https://example.org/campus)", page.footer)
                self.assertNotIn("Ancien libellé", page.content)
                self.assertNotIn("imbriqué", page.content)
                self.assertNotIn("https://example.org/invisible", dict(page.links))

    def test_decorative_bold_and_unrecognized_classes_are_preserved(self):
        page = extract_page('''<main><h2><strong>Les</strong> Crous</h2>
            <p class="sr-only-example">Visible</p>
            <a href="/aide" aria-label="Aide"><i></i></a></main>''', URL)
        self.assertIn("## **Les** Crous", page.content)
        self.assertIn("Visible", page.content)
        self.assertIn("[Aide](https://example.org/aide)", page.content)

    def test_empty_accessible_link_does_not_repeat_same_local_link(self):
        page = extract_page('''<main><article><div><h4><a href="/article">Un titre</a></h4>
            <a href="https://example.org/article" aria-label="Un titre"></a></div>
            <h2><a href="/article">Un titre</a></h2></article></main>''', URL)
        self.assertEqual(page.content.count("Un titre"), 2)
        self.assertIn("#### [Un titre]", page.content)
        self.assertIn("## [Un titre]", page.content)

    def test_empty_link_is_kept_when_redundancy_is_uncertain(self):
        cases = (
            ('<a href="/autre" aria-label="Un titre"></a>', ''),
            ('<a href="/article" aria-label="Lire cet article"></a>', ''),
            ('<a href="/article" aria-label="Un titre"></a>', '<p>Autre information.</p>'),
        )
        for empty, extra in cases:
            with self.subTest(empty=empty, extra=extra):
                prepared = prepare_html(f'<main><div><h4><a href="/article">Un titre</a></h4>{empty}{extra}</div></main>', URL)
                self.assertEqual(prepared.html.count('<a href='), 2)

    def test_existing_text_is_never_deduplicated(self):
        page = extract_page('''<main><div><a href="/article">Un titre</a>
            <a href="/article">Un titre</a></div><section>
            <a href="/article" aria-label="Un titre"></a></section></main>''', URL)
        self.assertEqual(page.content.count("Un titre"), 3)

    def test_hidden_theme_metadata_does_not_pollute_title(self):
        page = extract_page('''<title>Accueil — Site</title><main>
            <span class="entry-title rich-snippet-hidden">Accueil</span>
            <span class="vcard rich-snippet-hidden">Auteur caché</span>
            <span class="updated rich-snippet-hidden">2026-01-01</span>
            <p>Les services.</p></main>''', URL)
        self.assertEqual(page.title, "Accueil")
        self.assertTrue(page.content.startswith("# Accueil\n"))
        self.assertNotIn("Auteur caché", page.content)
        self.assertNotIn("2026-01-01", page.content)

    def test_empty_background_anchor_uses_unambiguous_card_label(self):
        page = extract_page('''<main><div class="fusion-layout-column">
            <a class="fusion-column-anchor" href="/sante"><span></span></a>
            <p>Santé<br>étudiante</p></div></main>''', URL)
        self.assertIn("[Santé étudiante](https://example.org/sante)", page.content)
        self.assertEqual(page.content.count("Santé étudiante"), 1)

    def test_ambiguous_card_keeps_all_text_and_url(self):
        page = extract_page('''<main><div class="fusion-layout-column">
            <a class="fusion-column-anchor" href="/planning"></a>
            <p>Planning</p><p>Consigne particulière.</p></div></main>''', URL)
        self.assertIn("https://example.org/planning", page.content)
        self.assertIn("Planning", page.content)
        self.assertIn("Consigne particulière.", page.content)

    def test_prepared_dom_removes_actions_and_preserves_semantics(self):
        prepared = prepare_html('''<main class="theme" onclick="action()">
            <!-- commentaire --><script>danger()</script>
            <p style="display:none">Invisible</p>
            <button onclick="action()">Contacter</button>
            <input value="privé"><ul><li>Rendez-vous</li></ul></main>''', URL)
        for removed in ("onclick", "class=", "style=", "script", "commentaire", "Invisible", "privé", "button", "input"):
            self.assertNotIn(removed, prepared.html)
        self.assertIn("<p>Contacter</p>", prepared.html)
        self.assertIn("<ul><li>Rendez-vous</li></ul>", prepared.html)

    def test_theme_footer_uses_accessible_labels_and_keeps_links_separate(self):
        page = extract_page('''<main><p>Services</p>
            <div class="fusion-footer"><a href="/contact" aria-label="Contact"><i></i></a><a href="/aide"><img alt="Aide"></a></div>
            </main>''', URL)
        self.assertIn("[Contact](https://example.org/contact) [Aide](https://example.org/aide)", page.footer)
        self.assertEqual(page.content.count("[Contact]"), 1)

    def test_code_indentation_and_parentheses_in_links(self):
        page = extract_page('''<main><pre><code>if ok:\n    agir()\n</code></pre>
            <a href="/aide_(2026)">Aide</a></main>''', URL)
        self.assertIn("if ok:\n    agir()", page.content)
        self.assertIn("[Aide](https://example.org/aide_%282026%29)", page.content)
