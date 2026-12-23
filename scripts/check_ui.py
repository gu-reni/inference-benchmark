"""Run a two-backend smoke test against a local, integrated build."""
import argparse
import json
from pathlib import Path
from playwright.sync_api import expect, sync_playwright


def test_page(browser, url, image, output):
    page = browser.new_page(viewport={"width": 1280, "height": 920})
    page.set_default_timeout(35000)
    url = url.rstrip("/") + "/"
    page.goto(url)
    for engine in ("cpp", "python"):
        for body in (b"", b"not an image"):
            res = page.request.post(url + "api/" + engine + "/inference", data=body)
            assert res.status == 400, (engine, res.status)
    page.locator("input[type=file]").set_input_files(image)
    page.locator(".primary").click()
    expect(page.locator(".export")).to_be_enabled(timeout=34000)
    expect(page.locator("tbody tr")).to_have_count(5)
    with page.expect_download() as info:
        page.locator(".export").click()
    results = json.loads(info.value.path().read_text(encoding="utf8"))["results"]
    left, right = results["cpp"], results["python"]
    assert left["indices"] == right["indices"], results
    delta = max(abs(a-b) for a, b in zip(left["prob"], right["prob"]))
    assert delta < 1e-4, delta
    print("Top-5", left["indices"], "max abs probability difference", delta)
    for name, width, height in (("ai", 1280, 920), ("ai-mobile", 390, 844)):
        page.set_viewport_size({"width": width, "height": height})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        if output:
            output.mkdir(exist_ok=True, parents=True)
            page.screenshot(path=output / (name + ".png"), full_page=True, animations="disabled")
    page.get_by_text("端到端", exact=True).click()
    page.route("**/api/python/inference", lambda route: route.fulfill(status=503))
    page.locator(".primary").click()
    expect(page.get_by_text("服务错误 503")).to_be_visible(timeout=10000)
    expect(page.locator(".pair")).to_have_count(5, timeout=30000)
    expect(page.locator(".export")).to_be_disabled()
    page.unroute("**/api/python/inference")
    page.locator(".primary").click()
    expect(page.locator(".export")).to_be_enabled(timeout=34000)
    page.get_by_text("移除", exact=True).click()
    expect(page.locator(".primary")).to_have_text("试用示例")
    expect(page.locator(".primary")).to_be_enabled()
    expect(page.locator(".export")).to_be_disabled()
    expect(page.locator(".pair")).to_have_count(0)
    print("PASS: upload, errors, export, responsive, partial failure, retry, reset")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1/")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--browser", default="chrome")
    args = parser.parse_args()
    with sync_playwright() as w:
        b = w.chromium.launch(channel=args.browser)
        try:
            test_page(b, args.url, args.image, args.output)
        finally:
            b.close()
