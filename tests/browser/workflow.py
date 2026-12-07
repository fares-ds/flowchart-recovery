"""Exercise the local app in Chromium. Start the server before running this script."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / 'data/fork-study/example/test-branch-07-treatment.json'


def download(page, button):
    with page.expect_download() as event:
        page.get_by_role('button', name=button, exact=True).click()
    item = event.value
    return item.suggested_filename, item.path().read_text(encoding='utf-8')


def check_editor(page, origin):
    requests = []
    page.on('request', lambda request: requests.append(urlsplit(request.url)))
    page.goto(origin)
    page.get_by_label('OCR engine').select_option('tesseract')
    with page.expect_response(lambda res: res.url.endswith('/api/recover'), timeout=60_000) as recovery:
        page.get_by_role('button', name='Try an example').click()
    assert recovery.value.ok, recovery.value.text()
    result = recovery.value.json()
    expected = json.loads(FORK.read_text(encoding='utf-8'))
    expected['methods']['tracer'] = 'opencv_color_connectors_strict'
    assert result['graph'] == expected
    draft = page.get_by_role('textbox', name='Mermaid source')
    expect(draft).to_have_value(result['mermaid'])
    preview = page.get_by_role('img', name='Recovered Mermaid diagram')
    arrows = preview.locator('path.flowchart-link')
    expect(arrows).to_have_count(7)
    edited = result['mermaid'].rstrip() + '\n    n8 --> n7\n'
    draft.fill(edited)
    expect(arrows).to_have_count(8)
    expect(preview.locator('svg')).to_be_visible()

    name, source = download(page, 'Download Mermaid')
    assert name.endswith('.mmd') and source == edited
    name, source = download(page, 'Download original JSON')
    assert name.endswith('.json') and json.loads(source) == result['graph']
    page.get_by_role('button', name='Copy Mermaid').click()
    assert page.evaluate('navigator.clipboard.readText()') == edited

    draft.fill('flowchart TD\n    A[unterminated')
    expect(page.locator('#syntax-error')).to_be_visible()
    expect(arrows).to_have_count(8)
    expect(draft).to_have_value('flowchart TD\n    A[unterminated')
    draft.fill(result['mermaid'])
    expect(arrows).to_have_count(7)
    hosts = {url.netloc for url in requests if url.scheme in ('http', 'https')}
    assert hosts == {urlsplit(origin).netloc}, hosts


def check_model_choices(page, origin):
    """Exercise the four installed readers through the same upload and selector."""
    page.goto(origin)
    selector = page.get_by_label('OCR engine')
    sample = ROOT / 'data/flowgen-dev/graphviz_361.png'
    reference = json.loads((ROOT / 'data/connector-study/example.json').read_text())
    expected_labels = {node['id']: node['label'] for node in reference['nodes']}
    expected_pairs = {(edge['source'], edge['target']) for edge in reference['methods']['strict']['routes']}
    page.get_by_label('Screenshot file').set_input_files(str(sample))
    models = [
        ('glm', 'GLM-OCR', 'glm_ocr'),
        ('easyocr', 'EasyOCR', 'easyocr_english_g2'),
        ('ppocr', 'PP-OCRv6-small', 'ppocr_v6_small'),
        ('tesseract', 'Tesseract', 'tesseract_eng_psm6'),
    ]
    routes = None
    for key, name, method in models:
        expect(selector.get_by_role('option', name=name, exact=False)).to_be_enabled()
        selector.select_option(key)
        with page.expect_response(lambda res: res.url.endswith('/api/recover'), timeout=300_000) as recovery:
            page.get_by_role('button', name='Recover diagram').click()
        response = recovery.value
        assert response.ok, response.text()
        graph = response.json()['graph']
        assert len(graph['nodes']) == 8 and len(graph['edges']) == 9
        assert {(edge['source'], edge['target']) for edge in graph['edges']} == expected_pairs
        matches = sum(node['label'] == expected_labels[node['id']] for node in graph['nodes'])
        assert matches > 0, f'{name} did not read any reference labels correctly'
        assert graph['methods']['ocr'] == method
        if routes is None:
            routes = graph['edges']
        assert graph['edges'] == routes
        expect(page.locator('#caption')).to_contain_text(name)
        print(f'{name}: {matches}/8 exact labels and 9/9 directed connections.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--chrome', action='store_true', help='Use an installed Google Chrome browser.')
    parser.add_argument('--all-engines', action='store_true', help='Exercise all four OCR engines on graphviz_361.')
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='chrome' if args.chrome else None)
        context = browser.new_context(permissions=['clipboard-read', 'clipboard-write'])
        try:
            page = context.new_page()
            check_editor(page, args.url)
            if args.all_engines:
                check_model_choices(page, args.url)
        finally:
            browser.close()
    print('Passed: fork recovery, live edit, copy, both downloads and syntax-error recovery.')


if __name__ == '__main__':
    main()
