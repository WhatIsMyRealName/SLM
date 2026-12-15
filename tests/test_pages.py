"""Régressions du nettoyage HTML avant conversion en Markdown."""

import unittest

from scrapping.pages import extract_page, prepare_html


URL = "https://example.org/"


class HtmlPreparationTests(unittest.TestCase):
    def test_bad_links_preserve_text_and_other_destinations(self):
        page = extract_page('''<base href="https://["><main><a href="https://[">Plan</a>
            <a href="https://example.org:abc/">Guide</a><a href="/cours">Cours</a></main>''', URL)
        self.assertIn("Plan", page.content)
        self.assertIn("Guide", page.content)
        self.assertEqual(page.links, ((URL + "cours", "Cours"),))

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

    def test_form_heading_is_not_the_document_title(self):
        page = extract_page('''<title>Campus</title><main><form><h1>Newsletter</h1></form>
            <div class="block block-node-footer-info"><h2>Node Footer Info</h2>Publié hier</div>
            </main>''', URL)
        self.assertEqual(page.title, "Campus")
        self.assertTrue(page.content.startswith("# Campus\n"))
        self.assertIn("## Newsletter", page.content)
        self.assertNotIn("## Node Footer Info", page.content)
        self.assertIn("Publié hier", page.content)

    def test_visual_sections_require_repetition_and_comparable_styles(self):
        for size, small, expected in (("2rem", "1rem", True), ("27px", "15px", True),
                                      ("27px", "27px", False), ("27px", "1rem", False)):
            with self.subTest(size=size, small=small):
                page = extract_page(f'''<main>
                    <div style="--theme-font-size:{size};--theme-font-weight:700"><p>Aides</p></div>
                    <p style="font-size:{small}">Informations</p>
                    <p style="font-size:{size};font-weight:700">Démarches</p>
                    <article><div class="fusion-rollover-title"><a href="/a">Actualité</a></div>
                    <h2><a href="/a">Actualité</a></h2></article></main>''', URL)
                self.assertEqual("## Aides" in page.content, expected)
                self.assertEqual("### [Actualité]" in page.content, expected)
                self.assertEqual(page.content.count("Actualité"), 1)

    def test_card_keeps_description_outside_link(self):
        page = extract_page('''<main><a href="/vie"><div><h2>Vie <em>pratique</em></h2>
            <p>Logement et transport</p></div></a></main>''', URL)
        self.assertIn("## [Vie *pratique*](https://example.org/vie)\n\nLogement et transport", page.content)

    def test_only_exact_article_duplicates_are_removed(self):
        card = '''<article><h3 id="news">Atelier</h3><a href="/theme">Thème</a>
            <p>Lundi</p><a aria-labelledby="news" href="/atelier"></a></article>'''
        page = extract_page("<main>" + card * 2 + card.replace("Lundi", "Mardi") + "</main>", URL)
        self.assertEqual(page.content.count("### [Atelier](https://example.org/atelier)"), 2)
        self.assertEqual(page.content.count("Lundi"), 1)
        self.assertIn("Mardi", page.content)
        self.assertIn("[Thème]", page.content)

    def test_ambiguous_label_and_bare_links(self):
        page = extract_page('''<main><article><h2 id="x">Aides</h2>
            <a href="/a" aria-labelledby="x"></a><a href="/b" aria-labelledby="x"></a>
            </article></main>''', URL)
        self.assertIn("## Aides", page.content)
        for path in ("a", "b"):
            self.assertIn(f"<{URL}{path}>", page.content)

    def test_header_shortcuts_survive_once_without_global_menu(self):
        for tag in ("main", "section"):
            page = extract_page(f'''<body><header><nav><a class="btn" href="/menu">Menu</a></nav>
                <a class="fusion-button" href="/ent">ENT</a><a role="button" href="/faq">FAQ</a>
                </header><{tag}><a href="/faq">Questions</a></{tag}></body>''', URL)
            self.assertIn("## Accès rapides", page.content)
            self.assertIn("[ENT]", page.content)
            self.assertEqual(page.content.count("/faq"), 1)
            self.assertNotIn("Menu", page.content)

    def test_skip_target_moves_selector_but_keeps_all_options(self):
        page = extract_page('''<main><a class="skip-content" href="#end">Sauter</a>
            <div><ul><li><a href="/ville">Ville</a></li></ul></div><div id="end"></div>
            <p>Article</p></main>''', URL)
        self.assertLess(page.content.index("Article"), page.content.index("[Ville]"))
        self.assertNotIn("Sauter", page.content)

    def test_keep_only_identified_video_references(self):
        page = extract_page('''<main>
            <iframe title="Tutoriel" src="//www.youtube.com/embed/demo"></iframe>
            <iframe title="Captcha" src="https://example.org/recaptcha"></iframe>
            <iframe title="Faux" src="https://www.youtube.com.example.org/embed/demo"></iframe>
            <iframe hidden title="Masqué" src="https://player.vimeo.com/video/1"></iframe>
            </main>''', URL)
        self.assertEqual(page.content, "[Tutoriel](https://www.youtube.com/embed/demo)")

    def test_typography_preserves_words_and_code(self):
        page = extract_page('''<main><h1><strong>San</strong>té</h1>
            <p>Co\u200bntact <b>utile</b></p><code>a\u200bb</code></main>''', URL)
        self.assertEqual(page.title, "Santé")
        self.assertIn("Contact **utile**", page.content)
        self.assertIn("a\u200bb", page.content)

    def test_inactive_simulator_results_and_summary(self):
        page = extract_page('''<main><ul class="anchors">
            <li><a href="#error">Erreur</a></li><li><a href="#auto">Refus</a></li></ul>
            <form class="simulateur_bourse__form"><section class="active">Conditions</section>
            <section data-section="result"><h3 id="error">Erreur</h3><h3>Refus</h3>
            Montant vide <a href="/service">Service</a><a href="/service">Service</a></section></form>
            <details><summary>FAQ</summary>Réponse</details>
            <a href="/ailleurs#error">Autre site</a></main>''', URL)
        for text in ("Erreur", "Refus", "Montant vide", "#auto"):
            self.assertNotIn(text, page.content)
        for text in ("Conditions", "Réponse", "/ailleurs#error", "[Service]"):
            self.assertEqual(page.content.count(text), 1)

    def test_restaurant_link_and_time_slots(self):
        page = extract_page('''<main><select><optgroup label="Lundi"><option>Matin</option>
            <option>Midi</option></optgroup></select><ul><li><a href="/resto">
            <div class="restaurant_title">Le Patio</div><span>Campus</span><span>Ouvert</span>
            </a></li></ul></main>''', URL)
        self.assertIn("[Le Patio](https://example.org/resto)", page.content)
        self.assertIn("Campus Ouvert", page.content)
        self.assertIn("Lundi — Matin Midi", page.content)

    def test_lazy_media_and_fallback(self):
        page = extract_page('''<main>
            <iframe src="about:blank" title="Film" data-src="//www.youtube.com/embed/abc"></iframe>
            <iframe data-src="//www.youtube.com/embed/untitled"></iframe>
            <iframe title="Faux" data-src="//youtube.com.invalid/embed/abc"></iframe>
            <div style="display:none"><iframe title="Privé" data-src="//player.vimeo.com/video/1"></iframe></div>
            <iframe src="https://data.enseignementsup-recherche.gouv.fr/explore/embed/dataset/abc/map/"></iframe>
            <div><iframe title="Plan" src="//umap.openstreetmap.fr/fr/map/1"></iframe>
            <a href="//umap.openstreetmap.fr/fr/map/1">Agrandir</a></div></main>''', URL)
        self.assertIn("[Film](https://www.youtube.com/embed/abc)", page.content)
        self.assertIn("[Carte interactive]", page.content)
        self.assertEqual(page.content.count("umap.openstreetmap.fr"), 1)
        self.assertIn("[Agrandir]", page.content)
        self.assertEqual(len(page.links), 3)

    def test_table_headers_preserve_layout_table(self):
        for first in ('<td></td><th scope="col">Bus</th><th scope="col">Vélo</th>',
                      '<td>Âge</td><td>1<sup>re</sup> année</td><td>2e année</td>'):
            page = extract_page(f"<table><tr>{first}</tr><tr><td>A</td><td>B</td><td>C</td></tr></table>", URL)
            self.assertIn("C", page.content)
            self.assertIn("| --- |", page.content.splitlines()[1])
            self.assertNotIn("|  |  |  |", page.content)
        layout = prepare_html("<table><tr><td></td><td>Outils</td></tr></table>", URL)
        self.assertNotIn("<th>", layout.html)

    def test_static_summary_and_typography(self):
        page = extract_page('''<main><nav class="summary"><h2>Sommaire</h2></nav>
            <div class="wysiwyg"><h2 class="highlighted-title">Demande</h2>
            <strong>5</strong><b> mai</b></div>
            <div class="block-node-footer-info"><h2>Node Footer Info</h2>Publié</div>
            <div class="crous_name">Crous <div class="sep"></div> Lille</div></main>''', URL)
        for text in ("- Demande", "**5 mai**", "Publié", "Crous Lille"):
            self.assertIn(text, page.content)
        self.assertNotIn("Node Footer Info", page.content)
        self.assertFalse(page.links)

    def test_avada_visible_title_and_section_above_cards(self):
        page = extract_page('''<header><a class="btn" href="/">Retour</a></header><main>
            <span class="entry-title rich-snippet-hidden">Sante</span>
            <div class="fusion-text"><p>Santé</p></div>
            <div class="fusion-builder-row"><p style="font-size:30px;font-weight:700">Services</p>
            <a class="fusion-column-anchor" href="/a">A</a>
            <a class="fusion-column-anchor" href="/b">B</a></div></main>''', URL)
        self.assertEqual(page.title, "Santé")
        self.assertEqual(page.content.count("Santé"), 1)
        self.assertIn("## Services", page.content)
        self.assertNotIn("Retour", page.content)
