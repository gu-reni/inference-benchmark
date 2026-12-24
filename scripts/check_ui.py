"""Run a two-backend smoke test against a local, integrated build."""
import argparse
import json
from pathlib import Path
from playwright.sync_api import expect, sync_playwright


def test_report(page, output=None):
    page.route("**/resnet18-100.json", lambda route: route.fulfill(status=503))
    page.locator("#reportButton").click()
    expect(page.locator("#bench [role=alert]")).to_be_visible()
    page.unroute("**/resnet18-100.json")
    page.get_by_text("重新加载", exact=True).click()
    expect(page.locator(".benchRow")).to_have_count(4)
    with page.expect_download() as info:
        page.locator(".benchBottom a").click()
    raw = json.loads(info.value.path().read_text(encoding="utf8"))
    assert len(raw["samples"]) == raw["count"] == 100
    for i, pair in enumerate(raw["samples"]):
        assert pair["first"] == ("python" if i%2 else "cpp")
        assert pair["cpp"]["indices"] == pair["python"]["indices"]
        assert max(abs(a-b) for a,b in zip(pair["cpp"]["probabilities"],
                                           pair["python"]["probabilities"])) <= 1e-4
    for scope in ["inference", "http"]:
        if scope == "http":
            page.get_by_text("本机 HTTP", exact=True).click()
        for name in ("cpp", "python"):
            values = sorted(row[name][scope+"_us"] for row in raw["samples"])
            expected = [values[49], values[94], values[98], sum(values)/100]
            texts = page.locator(".barRow."+name+" code").all_text_contents()
            assert len(texts) == 4
            for text, value in zip(texts, expected):
                assert abs(float(text.split()[0])-value/1000) <= .00501
        if scope == "inference":
            for w in (1440, 390, 320):
                page.set_viewport_size({"width": w, "height": 940})
                assert page.locator("#bench").evaluate("e=>e.scrollWidth<=e.clientWidth")
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                if output and w!=320:
                    output.mkdir(exist_ok=True,parents=True)
                    page.screenshot(path=output/f"report-{w}.png")
    page.keyboard.press("Escape")
    expect(page.locator("#bench")).to_be_hidden()
    page.set_viewport_size({"width":1280,"height":920})
    print("PASS: report, retry, JSON, percentiles, responsive, Escape")


def test_page(browser, url, image, output):
    page = browser.new_page(viewport={"width": 1280, "height": 920})
    page.set_default_timeout(35000)
    url = url.rstrip("/") + "/"
    page.goto(url)
    test_report(page, output)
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
    for row in (left, right):
        phases = row["phases"]
        assert len(phases) == 5 and all(v >= 0 for v in phases.values())
        assert phases["model"] == row["model"]
        assert abs(sum(phases.values()) - row["total"]) < 1
    page.locator(".profile summary").click()
    expect(page.locator(".phaseRow")).to_have_count(5)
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
    successful = []
    page.on("request", lambda r: successful.append(r.url) if r.url.endswith("/api/cpp/inference") else None)
    page.locator(".retry").click()
    expect(page.locator(".export")).to_be_enabled(timeout=34000)
    assert not successful, "successful backend was posted twice"
    expect(page.locator(".summary")).to_contain_text("单侧重试")
    page.get_by_text("移除", exact=True).click()
    expect(page.locator(".primary")).to_have_text("试用示例")
    expect(page.locator(".primary")).to_be_enabled()
    expect(page.locator(".export")).to_be_disabled()
    expect(page.locator(".pair")).to_have_count(0)
    example_calls = []
    page.on("request", lambda r: example_calls.append(r.post_data_buffer) if r.url.endswith("?example=1") else None)
    page.locator(".primary").click()
    expect(page.locator(".export")).to_be_enabled(timeout=35000)
    assert len(example_calls) == 2 and not any(example_calls)
    expect(page.locator(".foot")).to_contain_text("两端类别与排序一致")
    print("PASS: upload, errors, export, responsive, single-side retry, reset, server-side example")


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
