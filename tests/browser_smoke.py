"""Exercise the published static entry point with Chromium and Playwright."""
import argparse
from pathlib import Path
import re
import sys

import numpy as np
from playwright.sync_api import expect, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from dataset import trees
from engine import Mixture


def run(url, executable):
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=executable, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1440, "height": 1040})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
        page.on("response", lambda response: errors.append(
            f"{response.status} {response.url}") if response.status >= 400 else None)
        page.goto(url, wait_until="networkidle")
        sampling, distribution, consistency = [page.locator("#" + section)
                                                for section in ("sampling", "distribution", "consistency")]
        sections = [sampling, distribution, consistency]

        def ready():
            for section in sections:
                expect(section.locator(".explorer")).to_have_attribute("aria-busy", "false")
                expect(section.locator(".load-status")).to_be_empty()

        def choose(section, title):
            section.get_by_role("button", name=title, exact=True).click()

        def strength(section, value):
            section.locator("[data-strength]").fill(str(value))

        def text(id_):
            return page.locator(id_).inner_text()

        expect(sampling.locator(".load-status")).to_be_empty()
        assert not page.evaluate("performance.getEntriesByType('resource').some(r => r.name.includes('density-A-8'))")
        distribution.scroll_into_view_if_needed()
        ready()
        page.evaluate("window.scrollTo(0, 0)")
        expect(sampling.locator(".score-key .katex")).to_have_count(4)
        expect(sampling.locator(".score-key button[data-overlay]")).to_have_count(3)
        expect(sampling.get_by_role("button", name="Guidance", exact=True)).to_have_count(0)
        expect(sampling.locator(".toolbar [data-overlay]")).to_have_count(0)
        expect(page.locator("#condition")).to_have_text("Nonzero residual detected")
        expect(sampling.locator("canvas")).to_have_count(1)
        expect(sampling.locator("#field-view-caption")).to_have_text("Full grid · raw scores")
        expect(sampling.locator("#sampling-plot-guide")).to_contain_text("All arrows use 1 score unit = 1 px.")
        guided = sampling.locator("#guided")
        bounds = guided.bounding_box()
        assert bounds["width"] > 700 and abs(bounds["width"] - bounds["height"]) < 1
        expect(sampling.locator("[data-strength]")).to_have_attribute("min", "0")
        expect(sampling.locator("[data-strength]")).to_have_attribute("max", "8")
        expect(page.locator("#particle-heading")).to_have_text("Particle 3")
        cover = page.evaluate("""async () => {
          const [{samplingViews}, manifest] = await Promise.all([
            import('./js/plots.js'), fetch('./data/manifest.json').then(r => r.json())
          ]);
          const load = async w => {
            const response = await fetch('./data/' + manifest.datasets['A-' + w].trajectory);
            const stream = response.body.pipeThrough(new DecompressionStream('gzip'));
            return new Float32Array(await new Response(stream).arrayBuffer());
          };
          const references = await Promise.all([load(1), load(0)]);
          const count = manifest.particles, last = manifest.displayFrames.length - 1;
          const views = samplingViews(references, count, last + 1);
          const {bound, center} = views.auto[0];
          if (bound !== 1.5 || views.full.bound !== 1.5 || center.some(value => value !== 0)) {
            throw new Error('Expected a centered ±1.5 starting and fixed viewport');
          }
          const spans = [0, 1].map(axis => {
            const xs = Array.from({length: count}, (_, i) => references[0][2 * (last * count + i) + axis]);
            return d3.quantile(xs, 0.975) - d3.quantile(xs, 0.025);
          });
          return Math.max(...spans) / (2 * views.auto[last].bound);
        }""")
        assert 0.45 < cover < 0.85, cover
        expect(sampling.get_by_role("button", name="CFG flow", exact=True)).to_have_attribute("aria-pressed", "true")
        expect(sampling.get_by_role("button", name="Conditional flow", exact=True)).to_have_attribute("aria-pressed", "false")
        first = text("#particle-description")
        choose(sampling, "Unconditional flow")
        expect(sampling.get_by_role("button", name="Unconditional flow", exact=True)).to_have_attribute("aria-pressed", "true")
        assert text("#particle-description") == first
        for field in ("Unconditional flow", "CFG flow", "Conditional flow"):
            choose(sampling, field)
        strength(sampling, 3)
        ready()
        expect(page.locator("#guided-label")).to_have_text("w = 3")
        strength(sampling, 1)
        ready()
        expect(page.locator("#guided-title")).to_have_text("Conditional flow")
        expect(page.locator("#guided-subtitle")).to_have_text("Exact conditional score · Gaussian start")
        before = text("#particle-description")
        guided.focus()
        page.keyboard.press("ArrowRight")
        expect(page.locator("#particle-heading")).to_have_text("Particle 4")
        assert text("#particle-description") != before
        choose(sampling, "Final")
        assert "t = 0" in text("#sampling-noise")
        page.evaluate("""() => {
          const canvas = document.querySelector('#guided');
          const ctx = canvas.getContext('2d');
          const {beginPath, moveTo, lineTo, stroke, strokeRect} = ctx;
          let start, end;
          window.plotStrokes = [];
          window.fieldWindows = [];
          ctx.strokeRect = function(...args) {
            window.fieldWindows.push(args);
            return strokeRect.apply(this, args);
          };
          ctx.beginPath = function() { start = end = null; return beginPath.call(this); };
          ctx.moveTo = function(x, y) { start ??= [x, y]; return moveTo.call(this, x, y); };
          ctx.lineTo = function(x, y) { end ??= [x, y]; return lineTo.call(this, x, y); };
          ctx.stroke = function(...args) {
            window.plotStrokes.push({color: this.strokeStyle, width: this.lineWidth, start, end,
              dashed: this.getLineDash().length > 0});
            return stroke.apply(this, args);
          };
        }""")
        trajectory = page.get_by_label("Selected trajectory", exact=True)
        trajectory.uncheck()
        count_without_path = page.evaluate("window.plotStrokes.splice(0).length")
        trajectory.check()
        assert page.evaluate("window.plotStrokes.splice(0).length") == count_without_path + 1
        expect(page.locator("#condition")).to_contain_text("R ≡ 0")
        expect(page.locator("#fp-value")).to_have_text("0")
        choose(sampling, "Reset")
        assert "t = 1" in text("#sampling-noise")
        assert "step 0/" in text("#sampling-noise")
        expect(page.locator("#sampling-density-guide")).to_contain_text("1σ circle has radius 1")
        def field_anchors():
            return page.evaluate("""window.plotStrokes.splice(0)
              .filter(entry => entry.color === '#299765' && entry.width < 2).map(entry => entry.start)""")

        anchors = field_anchors()
        assert len(anchors) >= 81
        assert len({x for x, y in anchors}) < len(anchors)
        assert len({y for x, y in anchors}) < len(anchors)
        page.locator("#guided").focus()
        page.keyboard.press("ArrowLeft")
        assert field_anchors() == anchors
        page.keyboard.press("ArrowRight")
        field_anchors()
        sampling.get_by_role("slider", name="Zoom", exact=True).fill("2")
        expect(page.locator("#sampling-zoom-value")).to_have_text("2×")
        zoomed_anchors = field_anchors()
        assert len(zoomed_anchors) > len(anchors)
        choose(sampling, "Reset")
        expect(sampling.get_by_role("slider", name="Zoom", exact=True)).to_have_value("1")
        assert field_anchors() == anchors
        sample_slider = page.locator("#sampling-frame")
        choose(sampling, "Play sampling animation")
        page.wait_for_function("Number(document.getElementById('sampling-frame').value) > 2")
        choose(sampling, "Pause sampling animation")
        assert int(sample_slider.input_value()) > 0
        expect(page.locator("#sampling-density-guide")).to_contain_text("target class density")
        assert text("#particle-heading") == "Particle 4"
        choose(sampling, "Class B")
        ready()
        strength(consistency, 0)
        ready()
        expect(page.locator("#guided-title")).to_have_text("Unconditional flow")
        expect(page.locator("#condition")).to_contain_text("R ≡ 0")
        for section in sections:
            expect(section.get_by_role("button", name="Class B")).to_have_attribute("aria-pressed", "true")
            expect(section.locator("[data-strength]")).to_have_value("0")
        strength(consistency, 4)
        ready()
        slider = page.locator("#distribution-frame")
        slider.focus()
        page.keyboard.press("End")
        assert page.locator("#consistency-frame").input_value() == slider.input_value()
        expect(page.locator("#condition")).to_have_text("Nonzero residual detected")
        assert float(text("#js-value").split()[0]) > 0.1
        choose(consistency, "Density-weighted F")
        expect(page.locator("#residual-subtitle")).to_contain_text("density-weighted")
        coordinate = text("#fp-point")
        page.locator("#residual").focus()
        page.keyboard.press("ArrowUp")
        assert text("#fp-point") != coordinate
        canvas = page.locator("#magnitude")
        canvas.click(position={"x": canvas.bounding_box()["width"] / 2 + 20, "y": 100})
        assert text("#fp-point") != coordinate
        assert "Tilted log-density" in text("#fp-values")
        page.get_by_label("Clean contours").check()
        page.locator("#js-chart svg rect").click(position={"x": 40, "y": 20})
        assert int(slider.input_value()) < 10

        # Rapid updates should leave fields and readouts keyed to the latest settings.
        for w in (3, 8, 7):
            strength(distribution, w)
        ready()
        expect(page.locator("#guided-label")).to_have_text("w = 7")
        assert "w = 7" in text("#particle-description")
        parity = page.evaluate("""async () => {
          const {makeScoreQuery} = await import('./js/math.js');
          const dataset = await (await fetch('./data/gmm.json')).json();
          const query = makeScoreQuery(dataset);
          return [[0, .05, 'A', [0, .03]], [1, Math.hypot(.2, .02), 'B', [.42, -.6]],
                  [0, 1, 'A', [2, -1.5]]].flatMap(([label, sigma, target, pt]) =>
                    [0, 1, 4, 8].map(w => [label, sigma, pt, w, query(pt, sigma, target, w)]));
        }""")
        gmm = Mixture(trees())
        for label, sigma, pt, w, js in parity:
            c, u, su, guidance = gmm.fields(np.array([pt]), sigma, label)
            np.testing.assert_allclose(js["conditional"], c[0, 1:3], atol=1e-9)
            np.testing.assert_allclose(js["unconditional"], su[0, :2], atol=1e-9)
            np.testing.assert_allclose(js["guidance"], guidance[0], atol=1e-9)
            np.testing.assert_allclose(js["cfg"], (1 - w) * su[0, :2] + w * c[0, 1:3], atol=1e-9)
            if w in (0, 1):
                assert js["cfg"] == js["unconditional" if w == 0 else "conditional"]
            np.testing.assert_allclose([js["logConditional"], js["logUnconditional"]],
                                       [c[0, 0], u[0]], atol=1e-9)

        diversity = page.locator("#diversity")
        choose(diversity, "Class A")
        strength(diversity, 8)
        ready()
        expect(diversity.locator("#diversity-effective")).to_have_text("5.63 → 3.08")
        expect(diversity.locator("#diversity-probability")).to_have_text("69.2% → 98.8%")
        expect(diversity.locator("#branch-report")).to_contain_text("458 of the 458")
        expect(diversity.locator("#branch-map")).to_have_attribute("aria-label", "Trunk highlighted on the Class A tree")
        choose(sampling, "0.02")
        ready()
        choose(diversity, "Trace a redirected particle")
        ready()
        expect(sampling.get_by_role("button", name="0", exact=True)).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#particle-heading")).to_have_text("Particle 1088")
        expect(page.locator("#sampling-noise")).to_contain_text("t = 0")
        choose(diversity, "Left → right")
        expect(diversity.locator("#branch-map")).to_have_attribute("aria-label", "Left → right highlighted on the Class A tree")
        strength(diversity, 3)
        ready()
        expect(sampling.locator("[data-strength]")).to_have_value("3")
        expect(diversity.locator("#diversity-effective")).to_have_text("5.63 → 6.87")
        strength(diversity, 1)
        ready()
        expect(diversity.locator("#trace-branch")).to_be_hidden()

        choose(sampling, "Reset")
        guided.scroll_into_view_if_needed()
        box = guided.bounding_box()
        side = min(box["width"], box["height"]) - 48
        cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        selected = text("#particle-heading")
        page.mouse.move(cx + 0.12 * side, cy - 0.34 * side)
        page.mouse.down()
        page.mouse.move(cx + 0.39 * side, cy - 0.10 * side, steps=5)
        expect(sampling.locator(".zoom-box:visible")).to_have_count(1)
        page.mouse.up()
        expect(sampling.locator(".zoom-box:visible")).to_have_count(0)
        assert float(sampling.locator("#sampling-zoom").input_value()) > 3
        assert text("#particle-heading") == selected
        for frame in (2, 4):
            sampling.locator("#sampling-frame").fill(str(frame))
            guided.scroll_into_view_if_needed()
            click_box = guided.bounding_box()
            guided.click(position={"x": click_box["width"] / 2, "y": click_box["height"] / 2})
            location = re.search(r"\(x, y\) = \(([\d.]+), ([\d.]+)\)", text("#particle-description"))
            assert location, text("#particle-description")
            np.testing.assert_allclose([float(v) for v in location.groups()], [0.765, 0.66], atol=0.04)
        choose(sampling, "Fit view")
        expect(sampling.locator("#sampling-zoom")).to_have_value("1")
        expect(sampling.locator("#sampling-frame")).to_have_value("4")

        strength(sampling, 4)
        ready()
        page.evaluate("window.plotStrokes.length = 0")
        choose(sampling, "Final")
        noise = sampling.get_by_role("slider", name="Sampling time")
        final_frame = noise.input_value()
        original = guided.evaluate("canvas => canvas.toDataURL()")
        js_value = text("#js-value")

        def target_outlines():
            return page.evaluate("""window.plotStrokes.filter(({color}) => color.startsWith('rgba(166, 89, 54,'))
              .map(({start, end}) => [start, end])""")

        clean_outlines = target_outlines()
        assert len(clean_outlines) == 3
        page.evaluate("window.plotStrokes.length = 0")
        choose(sampling, "0.2")
        ready()
        expect(noise).to_have_value(final_frame)
        expect(sampling.locator("#sampling-density-guide")).to_contain_text("at the chosen target noise")
        expect(sampling.get_by_role("button", name="0.2", exact=True)).to_have_attribute("aria-pressed", "true")
        assert text("#js-value") == js_value
        assert guided.evaluate("canvas => canvas.toDataURL()") != original
        blurred_outlines = target_outlines()
        assert len(blurred_outlines) == 3 and blurred_outlines != clean_outlines
        page.evaluate("window.plotStrokes.length = 0")
        noise.fill("28")
        assert target_outlines() != blurred_outlines
        expect(sampling.locator("#sampling-density-guide")).to_contain_text("at the current noise level")
        expect(noise).to_have_attribute("aria-valuetext", re.compile(r"^Time 0\.0149"))
        expect(sampling.get_by_role("button", name="0.2", exact=True)).to_have_attribute("aria-pressed", "true")
        choose(sampling, "0.02")
        ready()
        expect(noise).to_have_value("28")
        expect(sampling.get_by_role("button", name="0.02", exact=True)).to_have_attribute("aria-pressed", "true")
        choose(sampling, "Example point")
        expect(noise).to_have_value("28")
        expect(page.locator("#particle-heading")).to_have_text("Free probe")
        choose(sampling, "Unconditional flow")
        page.evaluate("window.plotStrokes.length = 0")
        choose(sampling, "CFG flow")
        def highlighted_fields():
            return page.evaluate("""() => Object.fromEntries(window.plotStrokes.splice(0)
              .filter(({width, dashed}) => Math.abs(width - 2.2) < 1e-5 && !dashed)
              .map(({color, start, end}) => [color, {start, end}]))""")

        def delta(arrows, color):
            return np.subtract(arrows[color]["end"], arrows[color]["start"])

        addition = page.evaluate("""window.plotStrokes.filter(({color, dashed}) => color === '#7295b9' && dashed)
          .map(({start, end}) => ({start, end}))""")
        field = highlighted_fields()
        sigma = page.evaluate("""async () => {
          const manifest = await (await fetch('./data/manifest.json')).json();
          return Math.hypot(manifest.noise[manifest.displayFrames[28]], .02);
        }""")
        c, _, u, _ = gmm.fields(np.array([[0.15, -0.30]]), sigma, 0)
        uncond, cond = [score * [1, -1] for score in (u[0, :2], c[0, 1:3])]
        for color, score in [("#cb6255", uncond), ("#299765", cond), ("#9865c4", 4 * cond - 3 * uncond)]:
            np.testing.assert_allclose(delta(field, color), score, rtol=1e-9, atol=1e-9)
        assert all(vector["start"] == field["#cb6255"]["start"] for vector in field.values())
        assert len(addition) == 1 and addition[0]["start"] == field["#cb6255"]["end"]
        np.testing.assert_allclose(addition[0]["end"], field["#9865c4"]["end"], atol=1e-9)
        np.testing.assert_allclose(field["#299765"]["end"], np.add(addition[0]["start"],
            np.subtract(addition[0]["end"], addition[0]["start"]) / 4), atol=1e-9)
        for weight, reference in [(0, "#cb6255"), (1, "#299765")]:
            strength(sampling, weight)
            ready()
            coincident = highlighted_fields()
            assert coincident["#9865c4"] == coincident[reference]
        strength(sampling, 8)
        ready()
        stronger = highlighted_fields()
        assert stronger["#cb6255"] == field["#cb6255"]
        assert stronger["#299765"] == field["#299765"]
        np.testing.assert_allclose(delta(stronger, "#9865c4"), 8 * cond - 7 * uncond, atol=1e-9)
        expect(noise).to_have_value("28")
        sampling.get_by_role("slider", name="Zoom", exact=True).fill("2")
        zoomed = highlighted_fields()
        for color in stronger:
            np.testing.assert_allclose(delta(zoomed, color), delta(stronger, color), atol=1e-9)
        choose(sampling, "Fit view")
        full_outlines = target_outlines()
        highlighted_fields()
        readout = page.locator("#probe-values strong").all_inner_texts()
        page.evaluate("window.fieldWindows.length = 0")
        choose(sampling, "Density region")
        expect(sampling.get_by_role("button", name="Density region")).to_have_attribute("aria-pressed", "true")
        expect(sampling.locator("#field-view-caption")).to_contain_text("Density region")
        expect(noise).to_have_value("28")
        assert len(full_outlines) == 3 and target_outlines() == full_outlines
        assert page.locator("#probe-values strong").all_inner_texts() == readout
        expect(page.locator("#probe-values")).to_contain_text("hidden")
        assert not page.evaluate("window.fieldWindows.length")
        limit = float(re.search(r"≤ ([\d.]+) px", text("#field-view-caption")).group(1))
        grid_size = int(re.search(r"(\d+) per axis", text("#field-view-caption")).group(1))
        vectors = page.evaluate("""window.plotStrokes.filter(({color, width, dashed}) =>
          color === '#9865c4' && width < 2 && !dashed).map(({start, end}) => [start, end])""")
        assert vectors
        for start, end in vectors:
            assert np.linalg.norm(np.subtract(end, start)) <= limit + 0.1
        assert "#9865c4" not in highlighted_fields()
        choose(sampling, "Final")
        final_grid = int(re.search(r"(\d+) per axis", text("#field-view-caption")).group(1))
        assert final_grid > grid_size
        expect(sampling.locator("#field-view-caption")).to_contain_text(f"≤ {limit:g} px")
        final_count = page.evaluate("""window.plotStrokes.filter(({color, width, dashed}) =>
          color === '#9865c4' && width < 2 && !dashed).length""")
        assert 0 < final_count < len(vectors)
        noise.fill("28")
        page.evaluate("window.plotStrokes.length = 0")
        choose(sampling, "Full grid")
        assert not page.evaluate("window.fieldWindows.length")
        assert page.evaluate("""limit => window.plotStrokes.some(({color, width, dashed, start, end}) =>
          color === '#9865c4' && width < 2 && !dashed
            && Math.hypot(end[0] - start[0], end[1] - start[1]) > limit)""", limit)
        expect(noise).to_have_value("28")
        assert highlighted_fields() == stronger
        choose(sampling, "CFG flow")
        assert page.evaluate("window.plotStrokes.every(stroke => !stroke.dashed)")
        assert set(highlighted_fields()) == {"#299765", "#cb6255"}
        choose(sampling, "Play sampling animation")
        choose(sampling, "0.2")
        ready()
        expect(sampling.get_by_role("button", name="Pause sampling animation")).to_be_visible()
        page.wait_for_function("Number(document.getElementById('sampling-frame').value) > 28")
        choose(sampling, "Pause sampling animation")

        page.set_viewport_size({"width": 390, "height": 844})
        page.reload(wait_until="networkidle")
        distribution.scroll_into_view_if_needed()
        ready()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        expect(sampling.locator("canvas")).to_have_count(1)
        bounds = guided.bounding_box()
        assert bounds["width"] > 300 and abs(bounds["width"] - bounds["height"]) < 1
        assert diversity.locator(".branch-table").evaluate("el => el.scrollWidth <= el.clientWidth")
        assert page.locator("#hero-plot").is_visible()
        assert not errors, errors
        browser.close()
    print("Chromium passed desktop/mobile, controls, synchronization, SVG/Canvas rendering and Python–JS parity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:3000/")
    parser.add_argument("--chromium")
    args = parser.parse_args()
    run(args.url, args.chromium)
