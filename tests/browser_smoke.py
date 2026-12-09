"""Exercise the published static entry point with Chromium and Playwright."""
import argparse
from collections import Counter
import gzip
from pathlib import Path
import re
import sys
from urllib.parse import urljoin

import numpy as np
from playwright.sync_api import expect, sync_playwright
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from dataset import segment_geometry, trees
from engine import Mixture


def run(url, executable):
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=executable, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1440, "height": 1040}, reduced_motion="reduce")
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
            section.locator("[data-control=strength]").fill(str(value))

        def text(id_):
            return page.locator(id_).inner_text()

        expect(sampling.locator(".load-status")).to_be_empty()
        assert not page.evaluate("performance.getEntriesByType('resource').some(r => r.name.includes('density-A-8'))")
        condition = sampling.get_by_role("radiogroup", name="Tree condition")
        active_condition = condition.locator("input:checked")
        diversity_condition = page.locator("#diversity-condition input:checked")

        def choose_condition(key, group=condition):
            group.locator(f'input[value="{key}"] + img').click()

        expect(active_condition).to_have_value("A")
        all_paths = sampling.get_by_role("button", name="All trajectories", exact=True)
        expect(all_paths).to_have_attribute("aria-pressed", "true")
        expect(sampling.locator("#cohort-key")).to_be_visible()
        expect(sampling.locator("#cohort-key span")).to_have_text(["A left", "A right", "B left", "B right"])
        assert page.url == url
        all_paths.click()
        expect(condition.get_by_role("radio")).to_have_count(8)
        expect(condition.locator('input:checked + img')).to_have_attribute("data-preview", "A")
        expect(sampling.locator(".condition-picker #target-noise button")).to_have_count(6)
        thumbnails = condition.locator("img[data-preview][src]")
        expect(thumbnails).to_have_count(8)
        low_noise_cards = thumbnails.evaluate_all("cards => cards.map(card => card.src)")
        assert len(set(low_noise_cards)) == 8
        for picker in page.locator(".condition-options").all():
            strips = picker.locator(".condition-cross-section")
            fills = strips.evaluate_all("""strips => Object.fromEntries(strips.map(strip => [
                strip.closest('label').querySelector('input').value,
                Array.from(strip.querySelectorAll('rect'), rect => rect.getAttribute('fill'))
            ]))""")
            assert set(fills) == {"core", "edge"}
            assert fills["core"][0] != fills["core"][1] and fills["core"] == fills["edge"][::-1]
        coverage_icons = sampling.locator(".score-key [data-field-view] svg > path")
        arrow_counts = coverage_icons.evaluate_all("paths => paths.map(p => p.getAttribute('d').split('M').length - 1)")
        assert len(arrow_counts) == 2 and 0 < arrow_counts[1] < arrow_counts[0]
        choose_condition("A")
        distribution.scroll_into_view_if_needed()
        ready()
        page.evaluate("window.scrollTo(0, 0)")
        expect(sampling.locator(".score-key .katex")).to_have_count(4)
        expect(sampling.locator(".score-key button[data-overlay]")).to_have_count(3)
        expect(sampling.get_by_role("button", name="Guidance", exact=True)).to_have_count(0)
        expect(sampling.locator(".toolbar [data-overlay]")).to_have_count(0)
        expect(page.locator("#condition")).to_have_text("Nonzero residual detected")
        expect(sampling.locator("canvas")).to_have_count(1)
        expect(sampling.get_by_role("button", name="Density region", exact=True)).to_have_attribute("aria-pressed", "true")
        expect(sampling.locator("#field-view-caption")).to_contain_text("Density region · mask at step")
        expect(sampling.locator("#field-view-guide")).to_contain_text("95% density region")
        choose(sampling, "Full grid")
        expect(sampling.locator("#field-view-caption")).to_have_text("Full grid · 0.004 plot units per score unit")
        expect(sampling.locator("#field-view-guide")).to_contain_text("Full grid keeps each arrow tip")
        guided = sampling.locator("#guided")
        bounds = guided.bounding_box()
        assert bounds["width"] > 1000 and bounds["width"] > 1.5 * bounds["height"]
        detail = sampling.locator(".sampling-viewport #score-detail")
        expect(detail).to_be_hidden()
        expect(sampling.locator("[data-field-view]")).to_have_count(2)
        for section in [*sections, page.locator("#diversity")]:
            expect(section.locator("[data-control=strength]")).to_have_attribute("step", "0.001")
            expect(section.locator("[data-control=strength]")).to_have_attribute("max", "16")
        assert sampling.locator("[data-target-sigma]").all_text_contents() == ["0.01", "0.02", "0.04", "0.08", "0.16", "0.32"]
        auto = sampling.get_by_role("checkbox", name="Auto zoom")
        expect(auto).not_to_be_checked()
        expect(page.locator("#particle-heading")).to_have_text("Particle 3")
        zooms = page.evaluate("""async () => {
          const {autoSamplingView} = await import('./js/plots.js');
          return Array.from({length: 65}, (_, i) => autoSamplingView(1.5, i / 64, [0.45, 0.7]));
        }""")
        assert zooms[0] == {"bound": 1.5, "center": [0, 0]}
        assert zooms[-1] == {"bound": 1.5 / 12, "center": [0.45, 0.7]}
        ratios = np.array([1.5 / z["bound"] for z in zooms])
        assert np.all(np.diff(ratios) > 0) and max(ratios[1:] / ratios[:-1]) < 1.07
        expect(sampling.get_by_role("button", name="CFG flow", exact=True)).to_have_attribute("aria-pressed", "true")
        expect(sampling.get_by_role("button", name="Conditional flow", exact=True)).to_have_attribute("aria-pressed", "false")
        first = text("#particle-description")
        choose(sampling, "Unconditional flow")
        expect(sampling.get_by_role("button", name="Unconditional flow", exact=True)).to_have_attribute("aria-pressed", "true")
        assert text("#particle-description") == first
        for field in ("Unconditional flow", "CFG flow", "Conditional flow"):
            choose(sampling, field)
        strength(sampling, 0.5)
        ready()
        expect(page.locator("#guided-label")).to_have_text("w = 0.5")
        expect(page.locator("#guided-subtitle")).to_have_text("Interpolated score · Gaussian start")
        strength(sampling, 1)
        ready()
        expect(page.locator("#guided-title")).to_have_text("Conditional flow")
        expect(page.locator("#guided-subtitle")).to_have_text("Exact conditional score · Gaussian start")
        before = text("#particle-description")
        guided.focus()
        page.keyboard.press("ArrowRight")
        expect(page.locator("#particle-heading")).to_have_text("Particle 4")
        assert text("#particle-description") != before
        auto.check()
        choose(sampling, "Final")
        expect(page.locator("#auto-zoom-scale")).to_have_text("12×")
        assert "t = 0" in text("#sampling-noise")
        page.evaluate("""() => {
          const canvas = document.querySelector('#guided');
          const ctx = canvas.getContext('2d');
          const {beginPath, moveTo, lineTo, stroke, strokeRect, arc} = ctx;
          ctx.arc = function(x, y, r, ...args) {
            if (r === 4.4) window.sampleMarker = [x, y];
            return arc.call(this, x, y, r, ...args);
          };
          let start, end, last, segments;
          window.plotStrokes = [];
          window.fieldWindows = [];
          ctx.strokeRect = function(...args) {
            window.fieldWindows.push(args);
            return strokeRect.apply(this, args);
          };
          ctx.beginPath = function() { start = end = last = null; segments = 0; return beginPath.call(this); };
          ctx.moveTo = function(x, y) { start ??= [x, y]; return moveTo.call(this, x, y); };
          ctx.lineTo = function(x, y) {
            last = [x, y]; end ??= last; segments++;
            return lineTo.call(this, x, y);
          };
          ctx.stroke = function(...args) {
            window.plotStrokes.push({color: this.strokeStyle, width: this.lineWidth, alpha: this.globalAlpha, start, end, last, segments,
              dashed: this.getLineDash().length > 0});
            return stroke.apply(this, args);
          };
        }""")
        expect(sampling.get_by_role("checkbox", name="Selected particle paths")).to_have_count(0)
        expect(sampling.locator("#path-legend")).to_be_hidden()
        expect(all_paths).to_have_attribute("aria-pressed", "false")
        all_paths.click()
        strokes = page.evaluate("window.plotStrokes.splice(0).filter(s => s.segments === 64)")
        final_paths = [s for s in strokes if abs(s["width"] - 0.8) < 1e-5]
        assert len(final_paths) == 1200
        swatches = sampling.locator("#cohort-key span")
        expect(swatches).to_have_text(["A left", "A right", "B left", "B right"])
        stroke_colors = swatches.evaluate_all("""elements => {
          const ctx = document.createElement('canvas').getContext('2d');
          return elements.map(el => {
            ctx.strokeStyle = el.style.getPropertyValue('--dot') + '24';
            return ctx.strokeStyle;
          });
        }""")
        assert Counter(path["color"] for path in final_paths) == dict(zip(stroke_colors, [294, 315, 298, 293]))
        assert not any(s["width"] >= 1.7 for s in strokes)
        choose(sampling, "Fit view")
        fitted_paths = page.evaluate("window.plotStrokes.splice(0).filter(s => Math.abs(s.width - 0.8) < 1e-5)")
        assert len(fitted_paths) == 1200
        expect(auto).not_to_be_checked()
        expect(sampling.locator("#sampling-zoom")).to_have_value("1")
        expect(sampling.locator("#sampling-noise")).to_contain_text("t = 0")
        # Fit keeps the origin centered and the vertical span at three plot units.
        width, height = guided.evaluate("c => [c.clientWidth, c.clientHeight]")
        coords = re.search(r"\(x, y\) = \(([-.\d]+), ([-.\d]+)\)", text("#particle-description"))
        x, y = map(float, coords.groups())
        unit = (height - 48) / 3
        np.testing.assert_allclose(page.evaluate("window.sampleMarker"),
                                   [width / 2 + x * unit, height / 2 - y * unit], atol=1)
        all_paths.click()
        assert not page.evaluate("window.plotStrokes.splice(0).some(s => s.width < 1 && s.segments === 64)")
        expect(page.locator("#condition")).to_contain_text("R ≡ 0")
        expect(page.locator("#fp-value")).to_have_text("0")
        choose(sampling, "Reset")
        assert "t = 1" in text("#sampling-noise")
        assert "step 0/" in text("#sampling-noise")
        expect(page.locator("#sampling-density-guide")).not_to_contain_text("1σ")
        assert not page.evaluate("window.plotStrokes.some(s => s.color === '#49755e')")
        def field_anchors():
            return page.evaluate("""window.plotStrokes.splice(0)
              .filter(entry => entry.color === '#267bb8' && entry.width < 2).map(entry => entry.start)""")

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
        for axis in (0, 1):
            np.testing.assert_allclose(np.unique(np.array(zoomed_anchors)[:, axis]),
                                       np.unique(np.array(anchors)[:, axis]), atol=1e-8)
        choose(sampling, "Reset")
        expect(sampling.get_by_role("slider", name="Zoom", exact=True)).to_have_value("1")
        assert field_anchors() == anchors
        sample_slider = page.locator("#sampling-frame")
        choose(sampling, "Play time")
        page.wait_for_function("document.querySelector('#sampling-frame').valueAsNumber > 2 && !Number.isInteger(document.querySelector('#sampling-frame').valueAsNumber)")
        choose(sampling, "Pause time")
        assert float(sample_slider.input_value()) > 0
        expect(page.locator("#sampling-density-guide")).to_contain_text("density of the selected condition")
        assert text("#particle-heading") == "Particle 4"
        choose_condition("subtree")
        ready()
        strength(consistency, 0)
        ready()
        expect(page.locator("#guided-title")).to_have_text("Unconditional flow")
        expect(page.locator("#condition")).to_contain_text("R ≡ 0")
        for section in sections:
            if section is sampling:
                expect(active_condition).to_have_value("subtree")
            else:
                expect(section.get_by_role("button", name="Class B")).to_have_count(0)
            expect(section.locator("[data-control=strength]")).to_have_value("0")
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
        for w in (0.5, 8, 2):
            strength(distribution, w)
        ready()
        expect(page.locator("#guided-label")).to_have_text("w = 2")
        assert "w = 2" in text("#particle-description")
        parity = page.evaluate("""async () => {
          const {makeScoreQuery} = await import('./js/math.js');
          const dataset = await (await fetch('./data/gmm.json')).json();
          const query = makeScoreQuery(dataset);
          return [[0, .05, 'A', [0, .03]], [1, Math.hypot(.2, .02), 'B', [.42, -.6]],
                  [0, 1, 'A', [2, -1.5]]].flatMap(([label, sigma, target, pt]) =>
                    [0, 0.5, 1, 2, 4, 8].map(w => [label, sigma, pt, w, query(pt, sigma, target, w)]));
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
        choose_condition("A", diversity.get_by_role("radiogroup", name="Tree condition"))
        strength(diversity, 8)
        ready()
        expect(diversity.locator("#diversity-effective")).to_have_text("5.64 → 3.08")
        expect(diversity.locator("#diversity-probability")).to_have_text("69.2% → 98.8%")
        expect(diversity.locator("#branch-report")).to_contain_text("454 of the 454")
        expect(diversity.locator("#branch-map")).to_have_attribute("aria-label", "Trunk highlighted on Tree A")
        choose(sampling, "0.02")
        ready()
        choose(diversity, "Trace a redirected particle")
        ready()
        expect(sampling.get_by_role("button", name="0.02", exact=True)).to_have_attribute("aria-pressed", "true")
        stats = page.evaluate("fetch('./data/target-noise/diversity-0.02.json').then(r=>r.json()).then(d=>d.classes.A)")
        profile = stats["profiles"]["8"]
        destination = int(np.argmax(profile["moves"][0]))
        traced_id = profile["examples"][0][destination]
        expect(page.locator("#particle-heading")).to_have_text(f"Particle {traced_id + 1}")
        expect(page.locator("#sampling-noise")).to_contain_text("t = 0")
        expect(sampling.get_by_role("button", name="Full grid", exact=True)).to_have_attribute("aria-pressed", "true")
        expect(detail).to_be_visible()
        expect(page.locator('#path-legend [data-path-weight="1"]')).to_have_text("w = 1 ends in Trunk")
        expect(page.locator("#path-legend [data-path-weight]")).to_have_count(7)
        expect(page.locator('#path-legend [data-path-weight="8"]')).to_have_text("w = 8 ends in " + stats["branches"][destination]["label"])
        page.evaluate("window.plotStrokes.length = 0")
        sampling.locator("#sampling-frame").fill("15")
        expect(page.locator("#path-probability")).to_contain_text(re.compile(r"[0-9.]+% at w = 1 · [0-9.]+% at w = 8"))
        trails = page.evaluate("window.plotStrokes.splice(0).filter(s => s.segments === 15 && s.width >= 1.7)")
        assert len(trails) == 7 and len({s["color"] for s in trails}) == 7
        assert len({tuple(s["start"]) for s in trails}) == 1
        assert len({tuple(s["last"]) for s in trails}) == 7 and trails[-1]["width"] == 3
        all_paths.click()
        paths = page.evaluate("window.plotStrokes.splice(0).filter(s => s.width < 1 && s.segments === 15)")
        assert len(paths) == 1200 and any(p["start"] == trails[-1]["start"] and p["last"] == trails[-1]["last"] for p in paths)
        choose(sampling, "Reset")
        assert not page.evaluate("window.plotStrokes.splice(0).some(s => Math.abs(s.width - .8) < 1e-5)")
        all_paths.click()
        choose(sampling, "Full grid")
        choose(diversity, "Left → right")
        expect(diversity.locator("#branch-map")).to_have_attribute("aria-label", "Left → right highlighted on Tree A")
        trend_area = diversity.locator("#diversity-chart svg rect")
        trend_area.click(position={"x": trend_area.bounding_box()["width"] * (0.5 / 16), "y": 20})
        ready()
        expect(sampling.locator("[data-control=strength]")).to_have_value("0.5")
        expect(diversity.locator("#diversity-effective")).to_have_text(f'{stats["profiles"]["1"]["effective"]:.2f} → {stats["profiles"]["0.5"]["effective"]:.2f}')
        strength(diversity, 1)
        ready()
        expect(diversity.locator("#trace-branch")).to_be_hidden()

        # Take over the moving auto camera and zoom around an off-center cursor.
        auto.check()
        sampling.locator("#sampling-frame").fill("20")
        guided.scroll_into_view_if_needed()
        box = guided.bounding_box()
        page.mouse.move(box["x"] + 0.64 * box["width"], box["y"] + 0.38 * box["height"])
        guided.evaluate("""el => el.addEventListener('wheel', e => {
          window.wheelAnchor = [e.offsetX, e.offsetY];
        }, {once: true})""")
        marker_before = np.array(page.evaluate("window.sampleMarker"))
        old_scroll = page.evaluate("window.scrollY")
        page.mouse.wheel(0, -180)
        expect(auto).not_to_be_checked()
        anchor = np.array(page.evaluate("window.wheelAnchor"))
        np.testing.assert_allclose(page.evaluate("window.sampleMarker"),
                                   anchor + np.exp(0.36) * (marker_before - anchor), atol=0.1)
        page.mouse.wheel(0, 180)
        page.wait_for_function("p => Math.abs(window.sampleMarker[0] - p[0]) < 0.1", arg=marker_before.tolist())
        np.testing.assert_allclose(page.evaluate("window.sampleMarker"), marker_before, atol=0.1)
        assert page.evaluate("window.scrollY") == old_scroll
        for delta, expected in [(-5000, "12"), (5000, "0.5")]:
            page.mouse.wheel(0, delta)
            expect(sampling.locator("#sampling-zoom")).to_have_value(expected)

        choose(sampling, "Reset")
        guided.scroll_into_view_if_needed()
        box = guided.bounding_box()
        side = min(box["width"], box["height"]) - 48
        cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        selected = text("#particle-heading")
        before_pan = np.array(page.evaluate("window.sampleMarker"))
        page.mouse.move(cx + 0.12 * side, cy - 0.34 * side)
        page.mouse.down()
        page.mouse.move(cx + 0.39 * side, cy - 0.10 * side, steps=5)
        expect(guided).to_have_class(re.compile("is-panning"))
        page.mouse.up()
        expect(guided).not_to_have_class(re.compile("is-panning"))
        expect(sampling.locator("#sampling-zoom")).to_have_value("1")
        assert text("#particle-heading") == selected
        np.testing.assert_allclose(np.array(page.evaluate("window.sampleMarker")) - before_pan,
                                   [0.27 * side, 0.24 * side], atol=1)
        for frame in (2, 4):
            sampling.locator("#sampling-frame").fill(str(frame))
            guided.click(position={"x": box["width"] / 2, "y": box["height"] / 2})
            location = re.search(r"\(x, y\) = \(([-.\d]+), ([-.\d]+)\)", text("#particle-description"))
            assert location
            np.testing.assert_allclose([float(v) for v in location.groups()], [-0.81, 0.72], atol=0.04)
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
        choose(sampling, "0.16")
        ready()
        expect(noise).to_have_value(final_frame)
        expect(sampling.locator("#sampling-density-guide")).to_contain_text("at the chosen target noise")
        expect(sampling.get_by_role("button", name="0.16", exact=True)).to_have_attribute("aria-pressed", "true")
        assert text("#js-value") == js_value
        assert guided.evaluate("canvas => canvas.toDataURL()") != original
        blurred_outlines = target_outlines()
        assert len(blurred_outlines) == 3 and blurred_outlines != clean_outlines
        page.evaluate("window.plotStrokes.length = 0")
        noise.fill("28")
        assert target_outlines() != blurred_outlines
        expect(sampling.locator("#sampling-density-guide")).to_contain_text("at the current noise level")
        expect(noise).to_have_attribute("aria-valuetext", re.compile(r"^Time 0\.0149"))
        expect(sampling.get_by_role("button", name="0.16", exact=True)).to_have_attribute("aria-pressed", "true")
        choose(sampling, "0.02")
        ready()
        expect(noise).to_have_value("28")
        expect(sampling.get_by_role("button", name="0.02", exact=True)).to_have_attribute("aria-pressed", "true")
        sampling.get_by_role("checkbox", name="Auto zoom").uncheck()
        choose(sampling, "Example point")
        expect(noise).to_have_value("28")
        expect(page.locator("#particle-heading")).to_have_text("Pinned point")
        choose(sampling, "Unconditional flow")
        page.evaluate("window.plotStrokes.length = 0")
        choose(sampling, "CFG flow")
        def highlighted_fields():
            return page.evaluate("""() => Object.fromEntries(window.plotStrokes.splice(0)
              .filter(({width, dashed}) => Math.abs(width - 2.2) < 1e-5 && !dashed)
              .map(({color, start, end}) => [color, {start, end}]))""")

        def delta(arrows, color):
            return np.subtract(arrows[color]["end"], arrows[color]["start"])

        addition = page.evaluate("""window.plotStrokes.filter(({color, dashed}) => color === '#345978' && dashed)
          .map(({start, end}) => ({start, end}))""")
        field = highlighted_fields()
        sigma = page.evaluate("""async () => {
          const manifest = await (await fetch('./data/manifest.json')).json();
          return Math.hypot(manifest.noise[manifest.displayFrames[28]], .02);
        }""")
        c, _, u, _ = gmm.fields(np.array([[0.15, -0.30]]), sigma, 0)
        uncond, cond = [score * [1, -1] for score in (u[0, :2], c[0, 1:3])]
        canvas_size = np.array(guided.evaluate("el => [el.clientWidth, el.clientHeight]"))
        plot_pixels = min(canvas_size) - 48
        pixels_per_unit = plot_pixels / 3  # At 1× the domain is [-1.5, 1.5].
        full_scale = .004 * pixels_per_unit
        for color, score in [("#cb6255", uncond), ("#267bb8", cond), ("#13733e", 4 * cond - 3 * uncond)]:
            np.testing.assert_allclose(delta(field, color), full_scale * score, rtol=1e-9, atol=1e-9)
        assert all(vector["start"] == field["#cb6255"]["start"] for vector in field.values())
        assert len(addition) == 2 and addition[0]["start"] == field["#cb6255"]["end"]
        np.testing.assert_allclose(addition[0]["end"], field["#267bb8"]["end"], atol=1e-9)
        np.testing.assert_allclose(addition[1]["start"], field["#267bb8"]["end"], atol=1e-9)
        np.testing.assert_allclose(addition[1]["end"], field["#13733e"]["end"], atol=1e-9)
        for weight, reference in [(0, "#cb6255"), (1, "#267bb8")]:
            strength(sampling, weight)
            ready()
            coincident = highlighted_fields()
            assert coincident["#13733e"] == coincident[reference]
        strength(sampling, 8)
        ready()
        stronger = highlighted_fields()
        assert stronger["#cb6255"] == field["#cb6255"]
        assert stronger["#267bb8"] == field["#267bb8"]
        np.testing.assert_allclose(delta(stronger, "#13733e"), full_scale * (8 * cond - 7 * uncond), atol=1e-9)
        # The inset has its own calibrated scale and leaves the full field in place.
        expect(detail).to_be_visible()
        def inset_vectors():
            return np.array(detail.locator(".tips circle").evaluate_all("""els => {
              const origin = document.querySelector('#detail-vectors .origin');
              return els.map(e => ['cx', 'cy'].map(k => +e.getAttribute(k) - +origin.getAttribute(k)));
            }"""))
        for weight in (4, 8):
            strength(sampling, weight)
            ready()
            vectors = inset_vectors()
            scale = np.linalg.norm(vectors[1]) / np.linalg.norm(cond)
            np.testing.assert_allclose(vectors, scale * np.array([uncond, cond, weight*cond + (1-weight)*uncond]), atol=1e-9)
            for zoom in (0.5, 2, 1):
                sampling.locator("#sampling-zoom").fill(str(zoom))
                np.testing.assert_allclose(inset_vectors(), vectors, atol=1e-9)
        page.evaluate("window.plotStrokes.length = 0")
        choose(sampling, "Full grid")

        def full_grid_arrows():
            return page.evaluate("""window.plotStrokes.filter(s => s.width < 2 && (s.segments === 1 || s.segments === 3)
              && ['#cb6255', '#267bb8', '#13733e'].includes(s.color))""")

        def assert_full_grid(arrows, zoom, center, world_spacing):
            unit = pixels_per_unit * zoom
            pitch = world_spacing * unit
            starts = np.array([s["start"] for s in arrows])
            for axis in (0, 1):
                lines = np.unique(np.round(starts[:, axis], 7))
                # The two edge cells can be partial when zooming around the mouse.
                assert np.ceil((canvas_size[axis] - 48) / pitch) - 1 <= len(lines) <= np.ceil((canvas_size[axis] - 48) / pitch)
                np.testing.assert_allclose(np.diff(lines), pitch, atol=1e-6)
            for color, weight in [("#cb6255", 0), ("#267bb8", 1), ("#13733e", 8)]:
                vectors = [s for s in arrows if s["color"] == color]
                origins = np.array([s["start"] for s in vectors])
                points = center + (origins - canvas_size / 2) * [1, -1] / unit
                indices = points / world_spacing
                np.testing.assert_allclose(indices, np.rint(indices), atol=1e-8)
                displacement = .004 * gmm.cfg_score(points, sigma, 0, weight)
                # Compare the actual painted tips in plot coordinates, including shafts that leave the viewport.
                edge = center + np.sign(displacement) * (canvas_size - 48) / (2 * unit)
                edge_fraction = np.full_like(displacement, np.inf)
                np.divide(edge - points, displacement, out=edge_fraction, where=displacement != 0)
                fraction = np.minimum(1, edge_fraction.min(axis=1))
                tips = np.array([s["end"] for s in vectors])
                world_tips = center + (tips - canvas_size / 2) * [1, -1] / unit
                np.testing.assert_allclose(world_tips, points + fraction[:, None] * displacement, atol=1e-8)

        centered = np.zeros(2)
        initial_grid = full_grid_arrows()
        assert_full_grid(initial_grid, 1, centered, .25)
        highlighted_fields()
        expect(noise).to_have_value("28")
        zoom_slider = sampling.get_by_role("slider", name="Zoom", exact=True)
        # Between thresholds the grid moves with the camera. Each split retains the old world coordinates.
        for magnification, spacing in [(1.25, .25), (1.49, .25), (1.5, .125), (1.49, .25)]:
            zoom_slider.fill(str(magnification))
            assert_full_grid(full_grid_arrows(), magnification, centered, spacing)
            highlighted_fields()
        zoom_slider.fill("2")
        assert_full_grid(full_grid_arrows(), 2, centered, .125)
        zoomed = highlighted_fields()
        for color in stronger:
            np.testing.assert_allclose(delta(zoomed, color), 2 * delta(stronger, color), atol=1e-9)
        guided.scroll_into_view_if_needed()
        box = guided.bounding_box()
        page.mouse.move(box["x"] + box["width"] * .62, box["y"] + box["height"] * .37)
        guided.evaluate("""el => el.addEventListener('wheel', e => {
          window.fullGridPivot = [e.offsetX, e.offsetY];
        }, {once: true})""")
        page.mouse.wheel(0, -180)
        page.wait_for_function("window.fullGridPivot && document.querySelector('#sampling-zoom').valueAsNumber > 2")
        wheel_zoom = 2 * np.exp(.36)
        pivot = np.array(page.evaluate("window.fullGridPivot"))
        wheel_center = (pivot - canvas_size / 2) * [1, -1] * (3 / plot_pixels) * (1 / 2 - 1 / wheel_zoom)
        assert_full_grid(full_grid_arrows(), wheel_zoom, wheel_center, .125)
        highlighted_fields()
        for magnification, spacing in [(3, .0625), (6, .03125), (12, .015625)]:
            zoom_slider.fill(str(magnification))
            assert_full_grid(full_grid_arrows(), magnification, wheel_center, spacing)
            highlighted_fields()
        choose(sampling, "Fit view")
        assert full_grid_arrows() == initial_grid
        full_outlines = target_outlines()
        highlighted_fields()
        readout = page.locator("#probe-values strong").all_inner_texts()
        page.evaluate("window.fieldWindows.length = 0")
        choose(sampling, "Density region")
        expect(sampling.get_by_role("button", name="Density region")).to_have_attribute("aria-pressed", "true")
        expect(sampling.locator("#field-view-caption")).to_contain_text("mask at step 50")
        expect(noise).to_have_value("28")
        assert len(full_outlines) == 3 and target_outlines() == full_outlines
        assert page.locator("#probe-values strong").all_inner_texts() == readout
        assert not page.evaluate("window.fieldWindows.length")
        limit = float(re.search(r"≤ ([\d.]+) units", text("#field-view-caption")).group(1))
        grid_size = int(re.search(r"\d+ × (\d+) grid", text("#field-view-caption")).group(1))
        vectors = page.evaluate("""window.plotStrokes.filter(({color, width, dashed}) =>
          color === '#13733e' && width < 2 && !dashed).map(({start, end}) => [start, end])""")
        assert vectors
        assert page.evaluate("window.plotStrokes.some(s => s.dashed && s.color === '#637d92')")
        assert abs(limit - 2.4 * plot_pixels / 22) < .1
        def grid_coords(starts):
            return (np.array(starts) - canvas_size / 2) * np.array([1, -1]) / pixels_per_unit

        starts, ends = map(np.array, zip(*vectors))
        scale = float(re.search(r"([\d.]+) px/unit", text("#field-view-caption")).group(1))
        expected = scale * gmm.cfg_score(grid_coords(starts), sigma, 0, 8) * [1, -1]
        np.testing.assert_allclose(ends - starts, expected, rtol=.003, atol=1e-6)
        assert np.max(np.linalg.norm(ends - starts, axis=1)) > 15
        # A long arrow can follow a branch, but neither shafts nor dashed tip segments may cross its outline.
        clear = page.evaluate("""async () => {
          const {densityOutlineTest} = await import('./js/plots.js');
          const square = r => [[-r,-r], [r,-r], [r,r], [-r,r], [-r,-r]].map(p => p.map(v => v + 50));
          const shape = (...rings) => ({type: 'MultiPolygon', coordinates: [rings]});
          const density = {meta: {side: 100, bound: 50}, contours: [[shape(square(30), square(10)), shape(square(20))]]};
          const plot = {unit: 1, width: 100, height: 100, x: x => 50+x, y: y => 50-y};
          const test = densityOutlineTest(plot, density, 'A');
          const closeup = densityOutlineTest(plot, density, 'A', 2);
          const results = [[[25,25],[75,25]], [[10,50],[30,50]], [[30,50],[70,50]], [[45,50],[55,50]]]
            .map(([a,b]) => test(a,b));
          return [...results, test([26,36],[37,36]), closeup([26,36],[37,36])];
        }""")
        assert clear == [True, False, False, True, True, False]
        expect(detail).to_be_visible()
        for weight in [0, 0.5, 1, 4, 8]:
            page.evaluate("window.plotStrokes.length = 0")
            strength(sampling, weight)
            ready()
            tips = detail.locator(".tips circle").evaluate_all("els => els.map(e => [+e.getAttribute('cx'), +e.getAttribute('cy')])")
            u_tip, c_tip, cfg_tip = np.array(tips)
            np.testing.assert_allclose(cfg_tip, u_tip + weight * (c_tip - u_tip), rtol=1e-8, atol=1e-9)
            expect(detail.locator(".scale-label")).to_contain_text("score units")

        def assert_density_overlays_match():
            buttons = {"#267bb8": "Conditional flow", "#cb6255": "Unconditional flow", "#13733e": "CFG flow"}

            def strokes(color):
                return page.evaluate("""color => window.plotStrokes.filter(s => s.color === color && !s.dashed)
                  .map(s => [s.start, s.end, s.width])""", color)

            combined = {color: strokes(color) for color in buttons}
            for color, button in buttons.items():
                others = [other for other in buttons.values() if other != button]
                choose(sampling, others[0])
                page.evaluate("window.plotStrokes.length = 0")
                choose(sampling, others[1])
                assert strokes(color) == combined[color] and combined[color], button
                choose(sampling, others[0])
                page.evaluate("window.plotStrokes.length = 0")
                choose(sampling, others[1])
            return combined

        combined = assert_density_overlays_match()
        # The pin shows the complete comparison even where the density field omits a long CFG arrow.
        starts = [start for start, _, width in combined["#267bb8"] if width < 2]
        lengths = np.linalg.norm(gmm.cfg_score(grid_coords(starts), sigma, 0, 8), axis=1)
        x, y = next(point for point, length in zip(starts, lengths) if length > limit)
        detail.get_by_role("button", name="Close score details").click()
        expect(detail).to_be_hidden()
        choose(sampling, "CFG flow")
        choose(sampling, "CFG flow")
        expect(detail).to_be_hidden()
        for name in ("CFG flow", "Conditional flow", "Unconditional flow"):
            choose(sampling, name)
        page.evaluate("window.plotStrokes.length = 0")
        guided.click(position={"x": x, "y": y})
        expect(detail).to_be_visible()
        expect(page.locator("#path-legend")).to_be_hidden()
        expect(page.locator("#probe-values strong")).to_have_count(3)
        expect(page.locator("#probe-values small")).to_have_count(0)
        placed = highlighted_fields()
        assert set(placed) == {"#cb6255", "#267bb8", "#13733e"}
        for arrow in placed.values():
            np.testing.assert_allclose(arrow["start"], [x, y], atol=1.1)
        guided.press("Escape")
        expect(detail).to_be_hidden()
        assert highlighted_fields() == placed
        # Switching coverage must preserve all three painted shafts, even with the legend closed.
        for zoom in (0.5, 1):
            zoom_slider.fill(str(zoom))
            density_pin = highlighted_fields()
            assert set(density_pin) == set(placed)
            choose(sampling, "Full grid")
            assert highlighted_fields() == density_pin
            choose(sampling, "Density region")
            assert highlighted_fields() == density_pin
        strength(sampling, 2)
        adjusted = highlighted_fields()
        assert adjusted["#267bb8"] == placed["#267bb8"]
        assert adjusted["#cb6255"] == placed["#cb6255"]
        np.testing.assert_allclose(delta(adjusted, "#13733e"),
                                   2 * delta(placed, "#267bb8") - delta(placed, "#cb6255"), atol=1e-8)
        noise.fill("32")
        advanced = highlighted_fields()
        assert all(arrow["start"] == placed["#cb6255"]["start"] for arrow in advanced.values())
        noise.fill("28")
        strength(sampling, 8)
        for name in ("CFG flow", "Conditional flow", "Unconditional flow"):
            choose(sampling, name)
        choose(sampling, "Example point")
        # A small zoom around 1× retains nearby arrows and reversing the zoom restores the field.
        zoom_frames = {}
        for zoom in [.99, 1, 1.01, 2.7, 3, 2.7, 1.01, 1, .99, 1]:
            page.evaluate("window.plotStrokes.length = 0")
            zoom_slider.fill(str(zoom))
            arrows = [s for s in full_grid_arrows() if s["color"] == "#13733e"]
            assert arrows
            if zoom in zoom_frames:
                assert arrows == zoom_frames[zoom]
            zoom_frames[zoom] = arrows
        overview = np.array([s["start"] for s in zoom_frames[1]]) - canvas_size / 2
        for zoom in [.99, 1.01]:
            nearby = (np.array([s["start"] for s in zoom_frames[zoom]]) - canvas_size / 2) / zoom
            nearest = np.linalg.norm(overview[:, None] - nearby, axis=2).min(axis=1)
            assert np.mean(nearest < 4) > .9
        # Midpoints fade in while established points keep their opacity.
        translucent = [s for s in zoom_frames[2.7] if s["segments"] == 3]
        assert any(.32 < s["alpha"] < .36 for s in translucent)
        assert any(.67 < s["alpha"] < .69 for s in translucent)
        highlighted_fields()
        choose(sampling, "Final")
        expect(sampling.locator("#field-view-caption")).to_contain_text("mask at step 122")
        final_grid = int(re.search(r"\d+ × (\d+) grid", text("#field-view-caption")).group(1))
        assert grid_size < final_grid <= 43
        expect(sampling.locator("#field-view-caption")).to_contain_text(f"≤ {limit:g} units")
        final_count = page.evaluate("""window.plotStrokes.filter(({color, width, dashed}) =>
          color === '#13733e' && width < 2 && !dashed).length""")
        assert final_count > 0
        # Zoom into a branch and compare the painted origins with the Full grid at the same camera pose.
        guided.scroll_into_view_if_needed()
        box = guided.bounding_box()
        page.mouse.move(box["x"] + canvas_size[0] / 2 + plot_pixels * .21 / 3 * 12 / 11,
                        box["y"] + canvas_size[1] / 2 - plot_pixels * .507 / 3 * 12 / 11)
        page.mouse.wheel(0, -1600)
        expect(sampling.locator("#sampling-zoom")).to_have_value("12")
        for zoom, frame in [(3.6, 28), (12, 41), (12, 64)]:
            zoom_slider.fill(str(zoom))
            noise.fill(str(frame))
            page.evaluate("window.plotStrokes.length = 0")
            choose(sampling, "Full grid")
            grid_origins = {tuple(s["start"]) for s in full_grid_arrows()}
            page.evaluate("window.plotStrokes.length = 0")
            choose(sampling, "Density region")
            density_arrows = full_grid_arrows()
            density_origins = {tuple(s["start"]) for s in density_arrows}
            assert density_origins and density_origins <= grid_origins
            if frame == 64:
                # The endpoint cutoff still uses the original noise-dependent spacing.
                displacements = np.array([np.subtract(s["end"], s["start"]) for s in density_arrows])
                assert np.max(np.linalg.norm(displacements, axis=1)) <= 4 * plot_pixels / (final_grid + 1) + 1e-8
                assert_density_overlays_match()
        choose(sampling, "Fit view")
        noise.fill("28")
        page.evaluate("window.plotStrokes.length = 0")
        choose(sampling, "Full grid")
        assert not page.evaluate("window.fieldWindows.length")
        assert page.evaluate("""limit => window.plotStrokes.some(({color, width, dashed, start, end}) =>
          color === '#13733e' && width < 2 && !dashed
            && Math.hypot(end[0] - start[0], end[1] - start[1]) > limit)""", limit)
        expect(noise).to_have_value("28")
        assert highlighted_fields() == stronger
        choose(sampling, "CFG flow")
        assert not page.evaluate("window.plotStrokes.some(s => s.dashed && s.color === '#637d92')")
        assert set(highlighted_fields()) == {"#267bb8", "#cb6255", "#13733e"}
        choose(sampling, "Play time")
        choose(sampling, "0.16")
        ready()
        expect(sampling.get_by_role("button", name="Pause time")).to_be_visible()
        page.wait_for_function("Number(document.getElementById('sampling-frame').value) > 28")
        choose(sampling, "Pause time")

        # Every strength in the sweep changes all paths while diffusion time stays fixed.
        choose(sampling, "Final")
        choose(sampling, "Fit view")
        all_paths.click()
        expect(all_paths).to_have_attribute("aria-pressed", "true")

        def displayed_paths(weight):
            page.evaluate("window.plotStrokes.length = 0")
            strength(sampling, weight)
            ready()
            paths = page.evaluate("""window.plotStrokes.splice(0).filter(s => s.segments === 64 && s.width < 1)
              .map(s => [s.start, s.last])""")
            assert len(paths) == 1200
            return np.asarray(paths)

        lower, upper = displayed_paths(1.125), displayed_paths(1.25)
        interpolated = displayed_paths(1.237)
        np.testing.assert_array_equal(lower[:, 0], upper[:, 0])
        fraction = (1.237 - 1.125) / 0.125
        np.testing.assert_allclose(interpolated, lower + fraction * (upper - lower), atol=0.0001)
        assert np.max(abs(lower[:, 1] - upper[:, 1])) > 1
        expect(page.locator("#guided-label")).to_have_text("w = 1.237")
        expect(page.locator("#sweep-readout")).to_contain_text("w = 1.25")
        expect(page.locator("#distribution-measurement")).to_contain_text("measured w = 1")
        all_paths.click()
        playback = sampling.locator("#play-weight")
        page.evaluate("window.plotStrokes.length = 0")
        playback.click()
        page.wait_for_function("Number(document.getElementById('sampling-strength').value) > 1.5")
        playback.click()
        expect(noise).to_have_value("64")
        expect(all_paths).to_have_attribute("aria-pressed", "true")
        assert page.evaluate("window.plotStrokes.filter(s => s.segments === 64 && s.width < 1).length") >= 2400
        stopped = sampling.locator("#sampling-strength").input_value()
        page.wait_for_timeout(180)
        expect(sampling.locator("#sampling-strength")).to_have_value(stopped)

        # The two transports hand playback to one another without moving the paused axis.
        sample_slider.fill("21.5")
        choose(sampling, "w = 0")
        expect(sampling.locator("#sampling-strength")).to_have_value("0")
        expect(noise).to_have_value("21.5")
        choose(sampling, "Play w")
        page.wait_for_function("document.querySelector('#sampling-strength').valueAsNumber > 0.1")
        expect(noise).to_have_value("21.5")
        choose(sampling, "Play time")
        expect(playback).to_have_attribute("aria-pressed", "false")
        held_weight = sampling.locator("#sampling-strength").input_value()
        page.wait_for_function("document.querySelector('#sampling-frame').valueAsNumber > 22")
        expect(sampling.locator("#sampling-strength")).to_have_value(held_weight)
        choose(sampling, "Play w")
        expect(sampling.get_by_role("button", name="Play time")).to_have_attribute("aria-pressed", "false")
        held_frame = noise.input_value()
        choose(sampling, "w = 16")
        expect(sampling.locator("#sampling-strength")).to_have_value("16")
        expect(playback).to_have_attribute("aria-pressed", "false")
        expect(noise).to_have_value(held_frame)
        choose(sampling, "Final")
        choose(sampling, "0.32")
        ready()
        high_noise_cards = thumbnails.evaluate_all("cards => cards.map(card => card.src)")
        assert len(high_noise_cards) == 8 and all(a != b for a, b in zip(low_noise_cards, high_noise_cards))
        expect(page.locator("#diversity [data-preview-noise]")).to_contain_text("0.32")
        paths8 = displayed_paths(8)
        paths16 = displayed_paths(16)
        np.testing.assert_allclose(paths8[:, 0], paths16[:, 0], atol=1e-8)
        assert np.max(abs(paths16[:, 1] - paths8[:, 1])) > 1
        expect(page.locator("#distribution-measurement")).to_contain_text("measured w = 16")
        expect(page.locator("#sweep-readout")).to_contain_text("at w = 16")

        # All paths advance to actual intermediate positions at a fractional playhead.
        def time_tips(frame):
            page.evaluate("window.plotStrokes.length = 0")
            noise.fill(str(frame))
            return np.asarray(page.evaluate("""window.plotStrokes.filter(s => Math.abs(s.width - .8) < .00001)
              .map(s => s.last)"""))
        a, b = time_tips(15), time_tips(16)
        mid = time_tips(15.375)
        assert mid.shape == (1200, 2)
        np.testing.assert_allclose(mid, a + .375 * (b - a), atol=1e-6)
        expect(noise).to_have_attribute("aria-valuetext", re.compile(r"step 30.8 of 128"))
        # Advance w only, stop exactly at the upper endpoint, and restart at the lower endpoint.
        strength(sampling, 15.25)
        playback.click()
        page.wait_for_function("""() => {
          const w = Number(document.querySelector('#sampling-weight').value);
          return w > 15.25 && w < 16 && !Number.isInteger(w * 8);
        }""")
        expect(playback).to_have_attribute("aria-pressed", "false")
        expect(sampling.locator("#sampling-strength")).to_have_value("16")
        expect(noise).to_have_value("15.375")
        playback.click()
        page.wait_for_function("document.querySelector('#sampling-strength').valueAsNumber < 1")
        playback.click()

        joint = tuple(np.concatenate(pair) for pair in zip(*gmm.classes))
        joint[0][:] *= .5
        original = Mixture([joint])
        spatial_scores = page.evaluate("""async () => {
          const {makeScoreQuery, unpackConditionModel} = await import('./js/math.js');
          const json = file => fetch('./data/' + file).then(r => r.json());
          const [gmm, catalog] = await Promise.all([json('gmm.json'), json('conditions/index.json')]);
          const families = await Promise.all(catalog.families.map(json));
          const events = Object.assign({}, ...families.map(f => f.events)), models = new Map();
          for (const e of Object.values(events)) {
            if (!e.model || models.has(e.model.file + '/0')) continue;
            const r = await fetch('./data/' + e.model.file);
            const raw = await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
            unpackConditionModel(models, e.model, new Float32Array(raw));
          }
          const query = makeScoreQuery(gmm, events, models);
          return Object.entries(events).map(([id,e]) => ({id, model:e.model, ranges:e.ranges,
            positive:e.positive, prior:e.prior, fields:query([.22,.5],.12,id,8)}));
        }""")
        from spatial_conditions import BandScore, read_model
        for row in spatial_scores:
            point = np.array([[.22,.5]])
            if row.get("model"):
                data_dir = Path(__file__).resolve().parents[1] / 'data'
                model = BandScore(joint, read_model(data_dir, row["model"]),row["positive"],1)
                u, lp, grad = model.fields(point,.12)
                score = u[0,1:] + 8*grad[0]
                probability = np.exp(lp[0])
            else:
                ids = np.concatenate([np.arange(lo,hi) for lo,hi in row["ranges"]])
                c = Mixture([tuple(v[ids] for v in joint)]).evaluate(0,point,.12)[0]
                u = original.evaluate(0,point,.12)[0]
                score = 8*c[1:] - 7*u[1:]
                probability = np.exp(c[0]-u[0])
            np.testing.assert_allclose(row["fields"]["cfg"],score,atol=1e-8)
            np.testing.assert_allclose(row["fields"]["posterior"],probability,atol=1e-10)
        # The whole-tree event must leave every displayed trajectory invariant under w.
        choose_condition("all")
        ready()
        choose(sampling, "Final")
        expect(page.locator("#condition-size")).to_contain_text("254 of 254")
        expect(page.locator("#diversity-probability")).to_have_text("100.0% → 100.0%")
        fixed = displayed_paths(0)
        np.testing.assert_array_equal(fixed, displayed_paths(16))
        expect(page.locator("#condition-rows tr")).to_have_count(8)
        assert condition.get_by_role('radio').evaluate_all('items => items.map(x => x.value)') == [
            'all','A','subtree','root-to-tip','thick-root','slender-stems','core','edge']
        choose(sampling, "0.01")
        assert thumbnails.evaluate_all("cards => cards.map(card => card.src)") == low_noise_cards
        auto.uncheck()
        choose(sampling, "Reset")
        choose(sampling, "Final")
        if all_paths.get_attribute("aria-pressed") == "true":
            all_paths.click()

        def check_density_palette():
            # Compare actual plot pixels to Tree A's three translucent fills
            # composited on a transparent canvas in the same browser.
            matches = guided.evaluate("""canvas => {
              const strip = document.createElement('canvas');
              strip.width = 3; strip.height = 4;
              const ctx = strip.getContext('2d');
              // Gray complement contours can lie beneath any of the three peach fills.
              ctx.fillStyle = '#a8b2a52d';
              for (let row = 1; row < 4; row++) ctx.fillRect(0, row, 3, 4 - row);
              ['#e1ab8150', '#d1956a55', '#c6764859'].forEach((color, i) => {
                ctx.fillStyle = color;
                ctx.fillRect(i, 0, 3 - i, 4);
              });
              const swatches = ctx.getImageData(0, 0, 3, 4).data;
              const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
              const hits = [0, 0, 0];
              for (let i = 0; i < pixels.length; i += 4) {
                for (let j = 0; j < 3; j++) {
                  if (hits[j] >= 20) continue;
                  for (let row = 0; row < 4; row++) {
                    const offset = 4 * (3 * row + j);
                    const rgba = swatches.subarray(offset, offset + 4);
                    if (rgba.every((v, k) => Math.abs(v - pixels[i+k]) <= 3)) { hits[j]++; break; }
                  }
                }
                if (hits.every(n => n >= 20)) break;
              }
              return hits;
            }""")
            assert min(matches) == 20, (active_condition.input_value(), matches)

        choose_condition("A")
        ready()
        check_density_palette()
        shading = sampling.get_by_label("Shading", exact=True)
        expect(shading).to_be_hidden()
        for key in ["subtree", "root-to-tip", "thick-root", "slender-stems", "core", "edge"]:
            choose_condition(key)
            ready()
            if key in ("core", "edge"):
                expect(shading).to_be_visible()
                if key == "core":
                    expect(shading).to_have_value("regions")
                    check_density_palette()
                    band_cards = condition.locator('img[data-preview="core"], img[data-preview="edge"]')
                    regions = band_cards.evaluate_all("cards => cards.map(card => card.src)")
                shading.select_option("density")
                if key == "core":
                    assert all(a != b for a, b in zip(regions, band_cards.evaluate_all("cards => cards.map(card => card.src)")))
            else:
                expect(shading).to_be_hidden()
            check_density_palette()
            expect(diversity_condition).to_have_value(key)
            expect(condition.locator("input:checked + img")).to_have_attribute("data-preview", key)
            choose(sampling, "Density region")
            expect(page.locator("#field-view-caption")).to_contain_text("Density region")
            if key == "subtree":
                expect(page.locator("#condition-explanation")).to_contain_text("32 terminal tips")
                expect(page.locator("#condition-size")).to_contain_text("64 of 127")
            if key in ("core","edge"):
                expect(page.locator("#condition-size")).to_contain_text("50%")
                expect(page.locator("#branch-rows tr")).to_have_count(14)
                expect(page.locator("#condition-outcome-current")).to_contain_text("centerline offset")
        page.locator("#condition-rows").get_by_role("button", name="A · Root-to-tip path").click()
        ready()
        expect(active_condition).to_have_value("root-to-tip")
        # Sample the rendered fills independently of arrows and particle trails.
        for button in sampling.locator("[data-overlay]").all():
            if button.get_attribute("aria-pressed") == "true":
                button.click()
        auto.uncheck()
        choose(sampling, "Reset")
        choose(sampling, "Final")
        expect(sampling.locator("#path-legend")).to_be_hidden()
        if all_paths.get_attribute("aria-pressed") == "true":
            all_paths.click()
        strength(sampling, 0)
        starts, lengths, tangents, normals, widths = segment_geometry(joint)

        # Record the background just before the particles cover the narrow branches.
        guided.evaluate("""canvas => {
          const ctx = canvas.getContext('2d');
          const swatch = document.createElement('canvas').getContext('2d');
          swatch.fillStyle = '#263d337a';
          const fill = ctx.fill;
          ctx.fill = function(...args) {
            if (this.fillStyle === swatch.fillStyle)
              window.densityPixels = this.getImageData(0, 0, canvas.width, canvas.height).data;
            return fill.apply(this, args);
          };
        }""")

        choose(sampling, "Fit view")

        def sample_pixels(points, zoom):
            return np.array(guided.evaluate("""(canvas, [points, zoom]) => {
              const size = canvas.clientWidth, height = canvas.clientHeight;
              const unit = (Math.min(size, height) - 48) * zoom / 3;
              const ctx = canvas.getContext('2d'), dpr = ctx.getTransform().a;
              const pixels = window.densityPixels;
              return points.map(([x,y]) => {
                const col = Math.floor((size/2+x*unit)*dpr), row = Math.floor((height/2-y*unit)*dpr);
                const i = 4 * (row * canvas.width + col);
                return Array.from(pixels.slice(i, i + 4));
              });
            }""", [points.tolist(), zoom]))

        def warmth(points, zoom):
            rgba = sample_pixels(points, zoom)
            return rgba[:, 0] - rgba[:, 1]

        b_root = len(starts) // 2
        for key in ("root-to-tip", "core", "edge"):
            choose_condition(key)
            ready()
            family = "path" if key == "root-to-tip" else "band"
            event = page.request.get(urljoin(page.url, f"data/tree-conditions/{family}.json")).json()["events"][key]
            contour = event["contours"]
            payload = page.request.get(urljoin(page.url, "data/" + contour["file"])).body()
            raster = np.frombuffer(gzip.decompress(payload), "<f4")
            # Probe the clean path (including its tip) and transverse slices through both trees.
            ids = [lo // 8 for lo, _ in event["ranges"]] if family == "path" else [0, b_root]
            for spread, step in ((.01, "Final"), (.04, "Final"), (.32, "Final"), (.32, "Reset")):
                choose(sampling, str(spread))
                ready()
                choose(sampling, step)
                sigma = np.hypot(spread, 1 if step == "Reset" else 0)
                meta = next(frame for frame in contour["frames"] if np.isclose(frame["sigma"], sigma))
                side = meta["side"]
                density = raster[meta["offset"]:meta["offset"] + side**2].reshape(side, side)
                cutoff = min(meta["levels"][0])
                for seg in ids:
                    axis = starts[seg] + np.linspace(.12, 1, 29)[:, None] * lengths[seg] * tangents[seg]
                    for offset in (0, -1.55, 1.55):
                        points = axis + offset * widths[seg] * normals[seg]
                        cells = (points / meta["bound"] + 1) * side / 2 - .5
                        values = map_coordinates(density, cells[:, ::-1].T, order=1)
                        # Skip pixels close to the antialiased boundary of the outer contour.
                        decisive = (values > 1.35 * cutoff) | (values < .65 * cutoff)
                        if np.any(decisive):
                            warm = warmth(points[decisive], 1) > 15
                            agreement = (warm == (values[decisive] > cutoff)).mean()
                            assert agreement >= .85, (key, sigma, seg, offset, agreement)
                expect(page.locator("#sampling-density-guide")).to_contain_text(f"effective σ = {sigma:.3g}")
        choose(sampling, "Final")
        # The top twig protrudes beyond the subtree's 95% contour at this target noise.
        choose_condition("subtree")
        ready()
        choose(sampling, "0.08")
        ready()
        sampling.locator("#sampling-zoom").fill("0.97")
        twig, interior = warmth(np.array([[.555, 1.43], [.52, 1.18]]), .97)
        assert twig < 15 and interior > 25, (twig, interior)
        expect(page.locator("#condition-area-label")).to_have_text("Conditional density")
        # At σ=.04 the selected outer contours contain these cross-sections
        # beyond three intrinsic widths. Fixed-width axis strokes miss both flanks.
        choose(sampling, "0.04")
        for key, segments in (("thick-root", [0, b_root]),
                              ("slender-stems", [3, b_root + 3]), ("subtree", [0, 1])):
            choose_condition(key)
            ready()
            for zoom in (1, 1.4):
                sampling.locator("#sampling-zoom").fill(str(zoom))
                for segment in segments:
                    axis = starts[segment] + np.linspace(.3, .65, 13)[:, None] * lengths[segment] * tangents[segment]
                    side = 3.15 * widths[segment] * normals[segment]
                    mid, left, right = [np.median(warmth(axis + offset, zoom)) for offset in (0, -side, side)]
                    assert min(left, right) > 25, (key, zoom, segment, left, right)
                    assert mid > 25, (key, zoom, segment, mid)
                assert warmth(np.array([[-.85, .85]]), zoom)[0] < 15
        # At a fixed camera position the edge fill follows the time-varying outer contour.
        boundary_probe = np.array([[-.65, .6]])
        choose_condition("edge")
        ready()
        choose(sampling, "Reset")
        assert warmth(boundary_probe, 1)[0] > 30
        choose(sampling, "Final")
        assert warmth(boundary_probe, 1)[0] < 15
        # Check the actual fills at fixed positions, before the particle overlay.
        # The first probe is in a gap at low noise and inside the tree's blurred
        # outline at larger noise. The flanks of the roots enter the expanding
        # center band; the geometric center of a fork stays in the center band.
        shading.select_option("regions")
        gap = np.array([[.733, .565]])
        for key in ("edge", "core"):
            choose_condition(key)
            ready()
            expect(page.locator("#condition-area-label")).to_have_text("Edges" if key == "edge" else "Centerlines")
            expect(page.locator("#band-noise-key")).to_be_visible()
            opacity = {}
            for spread, step in ((.01, "Final"), (.01, "Reset"), (.32, "Final"), (.01, "Final")):
                choose(sampling, str(spread))
                ready()
                choose(sampling, step)
                narrow = spread == .01 and step == "Final"
                for zoom in (1, 2):
                    sampling.locator("#sampling-zoom").fill(str(zoom))
                    for seg in (0, 1, b_root, b_root + 1):
                        axis = starts[seg] + np.linspace(.3, .7, 17)[:, None] * lengths[seg] * tangents[seg]
                        flank = 1.5 * widths[seg] * normals[seg]
                        center, left, right = [np.median(warmth(axis + dx, zoom)) for dx in (0, -flank, flank)]
                        fork = warmth(starts[[seg]], zoom)[0]
                        expect_warm_center = key == "core"
                        assert (center > 25) == expect_warm_center and (fork > 25) == expect_warm_center
                        expect_warm_flanks = (key == "edge") if narrow else expect_warm_center
                        assert ((left > 25) == expect_warm_flanks and (right > 25) == expect_warm_flanks), (
                            key, spread, step, zoom, seg, left, right)
                    if zoom == 1:
                        opacity[spread, step] = sample_pixels(gap, zoom)[0, 3]
                if narrow:
                    check_density_palette()
            assert opacity[.01, "Final"] < 10, (key, opacity)
            assert opacity[.01, "Reset"] > opacity[.32, "Final"] + 15 > 60, (key, opacity)
        condition.evaluate("""group => {
          for (const id of ['core','thick-root','slender-stems']) group.querySelector(`input[value="${id}"]`).click();
        }""")
        ready()
        expect(page.locator("#sweep-readout")).to_contain_text("Slender stems")
        expect(page.locator("#condition-explanation")).to_contain_text("below")
        expect(diversity_condition).to_have_value("slender-stems")

        # A manifest that still lists a retired weight must not interrupt startup.
        def serve_extra_preset(route):
            response = route.fetch()
            manifest = response.json()
            manifest["presets"] = sorted([*manifest["presets"], 3])
            route.fulfill(response=response, json=manifest)

        page.route("**/data/manifest.json", serve_extra_preset)
        page.set_viewport_size({"width": 390, "height": 844})
        page.reload(wait_until="networkidle")
        expect(sampling.locator("#sampling-strength")).to_have_value("8")
        distribution.scroll_into_view_if_needed()
        ready()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        expect(sampling.locator("canvas")).to_have_count(1)
        bounds = guided.bounding_box()
        assert bounds["width"] > 300 and abs(bounds["width"] - bounds["height"]) < 1
        for mode in ("Full grid", "Density region"):
            choose(sampling, mode)
            expect(detail).to_be_hidden()
            guided.click(position={"x": bounds["width"] * .7, "y": bounds["height"] * .55})
            expect(detail).to_be_visible()
            card, chart = detail.bounding_box(), guided.bounding_box()
            assert chart["x"] <= card["x"] and card["x"] + card["width"] < chart["x"] + chart["width"] * .7
            assert chart["y"] <= card["y"] and card["y"] + card["height"] <= chart["y"] + chart["height"]
            assert chart["width"] == bounds["width"] and chart["height"] == bounds["height"]
            guided.press("Escape")
            expect(detail).to_be_hidden()
        cards = condition.locator(".condition-card")
        boxes = [card.bounding_box() for card in cards.all()]
        assert len({box["y"] for box in boxes}) == 2
        assert all(box["x"] >= 0 and box["x"] + box["width"] <= 390 for box in boxes)
        choose_condition("core")
        ready()
        active_condition.press("ArrowRight")
        expect(active_condition).to_have_value("edge")
        expect(diversity_condition).to_have_value("edge")
        ready()
        assert diversity.locator(".branch-table").evaluate("el => el.scrollWidth <= el.clientWidth")
        assert page.locator("#hero-plot").is_visible()
        page.goto(urljoin(url, "?condition=all&trajectories=all#guided-title"), wait_until="networkidle")
        expect(active_condition).to_have_value("all")
        expect(all_paths).to_have_attribute("aria-pressed", "true")
        expect(sampling.locator("#cohort-key")).to_be_visible()
        expect(sampling.locator("#cohort-key span")).to_have_count(4)
        all_paths.click()
        assert "trajectories=off" in page.url and "condition=all" in page.url
        page.reload(wait_until="networkidle")
        expect(all_paths).to_have_attribute("aria-pressed", "false")
        assert not errors, errors
        browser.close()
    print("Chromium passed desktop/mobile, controls, synchronization, SVG/Canvas rendering and Python–JS parity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:3000/")
    parser.add_argument("--chromium")
    args = parser.parse_args()
    run(args.url, args.chromium)
