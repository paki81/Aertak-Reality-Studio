"""What the studio draws: the project explorer, and a project's Process and Objects panels."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from aertak import APP_NAME, __version__, gpucheck
from aertak.projects import MODEL
from aertak.tools import STEP_TITLES, STEPS
from aertak.trash import BIN
from engine.frontend.viewer.session import format_count
from engine.frontend.viewer.ui.studio import (
    ACCENT,
    AMBER,
    BLUE,
    GREEN,
    ICON,
    RED,
    TEXT,
    TEXT_DIM,
    TEXT_FAINT,
    _elide_end,
    _hex,
    _label,
    _u32,
)

STATE_COLORS = {"running": AMBER, "queued": BLUE, "done": GREEN, "failed": RED, "stopped": TEXT_DIM,
                "new": TEXT_FAINT, "stopping": AMBER}
STATE_ICONS = {"running": "SPINNER", "queued": "CLOCK", "done": "CIRCLE_CHECK",
               "failed": "CIRCLE_XMARK", "stopped": "CIRCLE_STOP", "new": "CIRCLE"}


def clock(seconds: float) -> str:
    s = float(seconds or 0.0)
    if s < 60:
        return f"{s:.1f}s" if s < 10 else f"{s:.0f}s"
    m, s = divmod(int(s), 60)
    return f"{m}m {s:02d}s" if m < 60 else f"{m // 60}h {m % 60:02d}m"


def seconds_of(step: dict) -> float:
    if step["state"] == "running" and step.get("started"):
        return max(0.0, time.time() - step["started"])
    return float(step.get("seconds") or 0.0)


def progress_of(run: dict) -> float:
    steps = run["steps"]
    return sum(s["fraction"] for s in steps) / max(1, len(steps))


def settings_text(tool: dict, values: dict) -> str:
    """A step's main settings in a few words."""
    out = []
    for s in tool["settings"]:
        value = values.get(s["key"], s["default"])
        if s["kind"] == "choice" and not s["advanced"]:
            names = dict(zip(map(str, s["choices"]), s["names"]))
            out.append(names.get(str(value), str(value)))
    return ", ".join(out)


class StudioPanels:
    def __init__(self, link) -> None:
        self.link = link
        self.view = "process"
        self.search = ""
        self.selected: set[str] = set()
        self.batch_preset = ""
        self._thumbs = None
        self._dialog: dict | None = None
        self._feedback: dict | None = None
        self._opening = ""
        self.preset = ""
        self.steps: dict[str, dict] = {}
        self.edited = False
        self._steps_for = ""
        self.realign = False
        self.chunk = ""
        self._log_len = 0
        self._tile = -1
        self._form: dict[str, str] = {}
        self._tutorial_page = 0
        self._tutorial_active = False
        from aertak.studio.flat import FlatViews
        self.flat = FlatViews(self)

    # small pieces

    def _text(self, st, text: str, size: float = 1.0, color=TEXT, bold: bool = False) -> None:
        from imgui_bundle import imgui
        imgui.push_font(st.font_bold if bold else st.font_regular, st.font_size * size)
        st._colored(color, text, wrap=False)
        imgui.pop_font()

    def _tip(self, text: str) -> None:
        from imgui_bundle import imgui
        if text and imgui.is_item_hovered(imgui.HoveredFlags_.delay_normal.value
                                          | imgui.HoveredFlags_.allow_when_disabled.value):
            imgui.begin_tooltip()
            imgui.push_text_wrap_pos(imgui.get_font_size() * 24)
            imgui.text_wrapped(text)
            imgui.pop_text_wrap_pos()
            imgui.end_tooltip()

    def _icon_button(self, icon: str, name: str, tip: str = "", enabled: bool = True) -> bool:
        from imgui_bundle import imgui
        imgui.begin_disabled(not enabled)
        clicked = imgui.small_button(f"{getattr(ICON, icon) or name}##{name}")
        imgui.end_disabled()
        self._tip(tip)
        return clicked and enabled

    def _bar(self, fraction: float, color, height: float, text: str = "") -> None:
        from imgui_bundle import imgui
        imgui.push_style_color(imgui.Col_.plot_histogram.value, _u32(*color[:3], 0.75))
        imgui.progress_bar(max(0.0, min(1.0, fraction)), imgui.ImVec2(-1, height), text)
        imgui.pop_style_color()

    def _state_icon(self, state: str) -> None:
        from imgui_bundle import imgui
        color = STATE_COLORS.get(state, TEXT_DIM)
        icon = getattr(ICON, STATE_ICONS.get(state, "CIRCLE"))
        imgui.push_style_color(imgui.Col_.text.value, _u32(*color))
        imgui.text_unformatted(icon or "-")
        imgui.pop_style_color()

    def _combo(self, label: str, current: str, options: list[tuple[str, str]], width: float = -1) -> str | None:
        """A drop-down of (key, title); the key picked now, if any."""
        from imgui_bundle import imgui
        picked = None
        title = next((t for k, t in options if k == current), current or "Choose")
        imgui.set_next_item_width(width)
        if imgui.begin_combo(label, title):
            for key, name in options:
                if imgui.selectable(f"{name}##{key}", key == current)[0]:
                    picked = key
            imgui.end_combo()
        return picked

    def _preset_options(self) -> list[tuple[str, str]]:
        return [(p["name"], p["title"]) for p in self.link.presets]

    def _preset(self, name: str) -> dict | None:
        return next((p for p in self.link.presets if p["name"] == name), None)

    # the explorer

    def full_page(self, st, top: float, height: float, width: float) -> bool:
        from imgui_bundle import imgui
        explorer = self.link.page == "explorer"
        if explorer:
            W = imgui.WindowFlags_
            imgui.set_next_window_pos(imgui.ImVec2(0, top))
            imgui.set_next_window_size(imgui.ImVec2(width, height))
            imgui.push_style_var(imgui.StyleVar_.window_padding.value,
                                 imgui.ImVec2(28 * st.scale, 22 * st.scale))
            imgui.push_style_color(imgui.Col_.window_bg.value, _u32(*_hex(0x17191D)))
            if imgui.begin("##explorer", None, W.no_decoration.value | W.no_move.value
                           | W.no_saved_settings.value | W.no_bring_to_front_on_focus.value)[0]:
                imgui.pop_style_var()
                self._explorer(st, width)
            else:
                imgui.pop_style_var()
            imgui.end()
            imgui.pop_style_color()
        self._dialogs(st)
        self._tutorial(st)
        return explorer

    def start_tutorial(self) -> None:
        self._tutorial_page = 0
        self._tutorial_active = True

    def _tutorial(self, st) -> None:
        from imgui_bundle import imgui

        if self.link.tutorial_pending and not self._tutorial_active:
            self.start_tutorial()
        if not self._tutorial_active:
            return

        pages = (
            ("Welcome to Studio",
             "This tour introduces the main areas of Aertak Reality Studio. Use Next to move through it, or Skip to close it. You can start it again at any time from Help."),
            ("Projects and photos",
             "The Projects page lists your projects. Choose New project to pick a name, save location, and photo folders. Open... can open an existing Aertak project, an older survey, or a 3D model."),
            ("Process",
             "Inside a project, Process is where you choose a preset, select the steps to run, and change each tool's settings. Start the ticked steps as a batch, or run one step by itself. Progress and logs appear below."),
            ("Objects",
             "Objects lists each chunk's photos, alignments, and models. Select a finished result to show it. Right-click an item for actions such as compare, mark as best, refine, make maps, export, rename, or delete."),
            ("Viewer modes",
             "The bar above the view switches between 3D, Orthophoto, Surface model, and Photos. Map views include zoom and Fit controls and can use a background map when the photos have GPS. Photo view supports zoom, a thumbnail strip, and the arrow keys."),
            ("Region and camera tools",
             "Viewer tools below the Process and Objects panels include controls such as Big splats, reconstruction Region, measurements, saved views, and Camera path when available. The Region limits processing and display; the camera path animates and records a flight through a model."),
            ("Preferences and Help",
             "The Projects page's Local network panel contains network, storage, GPU, and licensing options. File > Preferences sets the reconstruction-region percentage and update checks. Help contains this tour, the online documentation, controls, and About."),
        )
        name = "###aertak_tutorial"
        if not imgui.is_popup_open(name):
            # A dialog or a menu closes the tour's window: go on from the same page once it is gone.
            P = imgui.PopupFlags_
            if self._dialog is None and not imgui.is_popup_open("", P.any_popup_id.value | P.any_popup_level.value):
                imgui.open_popup(name)
            return  # Drawn from the next frame: the Escape that closed a dialog must not close the tour too.
        vp, sc = imgui.get_main_viewport(), st.scale
        imgui.set_next_window_pos(vp.get_center(), imgui.Cond_.always.value, imgui.ImVec2(0.5, 0.5))
        imgui.set_next_window_size(imgui.ImVec2(min(560 * sc, vp.size.x - 16 * sc), 0))
        W = imgui.WindowFlags_
        if imgui.begin_popup_modal(name, None, W.no_title_bar.value | W.always_auto_resize.value)[0]:
            title, body = pages[self._tutorial_page]
            self._text(st, title, 1.35, bold=True)
            imgui.spacing()
            # As tall as the longest page, so that the buttons stay in place.
            wide = imgui.get_content_region_avail().x
            tall = max(imgui.calc_text_size(text, False, wide).y for _, text in pages)
            top = imgui.get_cursor_pos_y()
            imgui.text_wrapped(body)
            imgui.set_cursor_pos_y(top + tall + imgui.get_style().item_spacing.y)
            imgui.separator()
            st._dim(f"{self._tutorial_page + 1} of {len(pages)}", wrap=False)
            last = self._tutorial_page == len(pages) - 1
            third = (wide - 2 * imgui.get_style().item_spacing.x) / 3
            size = imgui.ImVec2(third, imgui.get_frame_height() * 1.25)
            closing = imgui.button("Skip", size) or imgui.is_key_pressed(imgui.Key.escape)
            imgui.same_line()
            imgui.begin_disabled(self._tutorial_page == 0)
            if imgui.button("Back", size):
                self._tutorial_page -= 1
            imgui.end_disabled()
            imgui.same_line()
            if st._primary_button("Finish" if last else "Next", width=third):
                closing = closing or last
                self._tutorial_page += not last
            if closing:
                imgui.close_current_popup()
                self._tutorial_active = False
                self.link.mark_tutorial_seen()
            imgui.end_popup()

    def _explorer(self, st, width: float) -> None:
        from imgui_bundle import imgui
        link, sc = self.link, st.scale
        self._text(st, APP_NAME, 1.9, bold=True)
        running = sum(r["state"] == "running" for r in link.runs)
        waiting = sum(r["state"] == "queued" for r in link.runs)
        line = f"{len(link.projects)} projects"
        if running or waiting:
            line += f",  {running} running" + (f",  {waiting} waiting" if waiting else "")
        st._dim(line if link.connected else link.problem, wrap=False)
        imgui.spacing()
        imgui.spacing()
        if st._primary_button(_label(ICON.PLUS, "New project"), width=160 * sc, enabled=link.connected):
            self.ask_new([])
        imgui.same_line()
        big = imgui.ImVec2(0, imgui.get_frame_height() * 1.25)
        if imgui.button(_label(ICON.FOLDER_OPEN, "Open..."), big):
            link.pick_file()
        self._tip("An Aertak project, an older survey (.perfgs) or a 3D model (.ply).")
        imgui.same_line()
        imgui.set_next_item_width(260 * sc)
        imgui.set_cursor_pos_y(imgui.get_cursor_pos_y() + imgui.get_frame_height() * 0.12)
        _, self.search = imgui.input_text_with_hint("##search", "Search projects", self.search)
        imgui.spacing()
        self._batch(st)
        imgui.spacing()
        side = 350 * sc
        space = imgui.get_content_region_avail()
        child = imgui.ChildFlags_
        imgui.push_style_color(imgui.Col_.child_bg.value, 0)
        if imgui.begin_child("##cards", imgui.ImVec2(space.x - side - 24 * sc, space.y)):
            self._cards(st)
        imgui.end_child()
        imgui.pop_style_color()
        imgui.same_line(0, 24 * sc)
        imgui.push_style_color(imgui.Col_.child_bg.value, _u32(*_hex(0x202329)))
        if imgui.begin_child("##side", imgui.ImVec2(side, space.y), child.borders.value
                             | child.always_use_window_padding.value):
            self._queue(st)
            self._access(st)
        imgui.end_child()
        imgui.pop_style_color()

    def _batch(self, st) -> None:
        """What to do with the ticked projects."""
        from imgui_bundle import imgui
        link = self.link
        self.selected &= {p["id"] for p in link.projects}
        if not self.selected:
            st._dim("Tick projects to process several, one after another or overlapping.", wrap=False)
            return
        imgui.align_text_to_frame_padding()
        imgui.text_unformatted(f"{len(self.selected)} ticked")
        imgui.same_line()
        self.batch_preset = self.batch_preset or link.default_preset
        picked = self._combo("##batch", self.batch_preset, self._preset_options(), 180 * st.scale)
        self.batch_preset = picked or self.batch_preset
        imgui.same_line()
        if imgui.button(_label(ICON.PLAY, "Process them")):
            order = [p["id"] for p in self._found() if p["id"] in self.selected]
            link.run(order, self.batch_preset)
            self.selected.clear()
        imgui.same_line()
        smart = link.settings.get("at_once") == "smart"
        changed, smart = imgui.checkbox("Overlap when the GPU has room", smart)
        if changed:
            link.set(at_once="smart" if smart else "one")
        self._tip("On: one project trains while the next aligns its photos. Off: strictly one after another.")
        imgui.same_line()
        if imgui.button("Clear"):
            self.selected.clear()

    def _found(self) -> list[dict]:
        word = self.search.strip().lower()
        return [p for p in self.link.projects if word in p["name"].lower()]

    def _cards(self, st) -> None:
        from imgui_bundle import imgui
        sc, gap = st.scale, 18 * st.scale
        found = self._found()
        if not found:
            imgui.dummy(imgui.ImVec2(0, 60 * sc))
            if not self.link.connected:
                st._dim(self.link.problem)
            elif self.search:
                st._dim("No project has that name.")
            else:
                self._text(st, "No projects yet", 1.3, bold=True)
                st._dim("Press New project, or drop a folder of drone photos here.")
            return
        avail = imgui.get_content_region_avail().x - 14 * sc
        columns = max(1, int((avail + gap) // (270 * sc + gap)))
        w = min(340 * sc, (avail - gap * (columns - 1)) / columns)
        for n, project in enumerate(found):
            if n % columns:
                imgui.same_line(0, gap)
            self._card(st, project, w)
            if n % columns == columns - 1 or n == len(found) - 1:
                imgui.dummy(imgui.ImVec2(0, gap * 0.4))

    def _thumb(self, st, project: dict):
        if self._thumbs is None:
            from engine.frontend.viewer.ui.photos import PhotoCache
            self._thumbs = PhotoCache()
        stamps = self._form.setdefault("stamps", {})
        path = Path(project["folder"]) / "chunks" / "chunk-1" / "cache" / "thumb.jpg"
        checked, stamp = stamps.get(project["id"], (0.0, None))
        if time.time() - checked > 3.0:
            try:
                now = path.stat().st_mtime_ns
            except OSError:
                now = None
            if now != stamp and stamp is not None:
                for key in [k for k in self._thumbs._textures if k[0] == str(path)]:
                    from engine.frontend.viewer.ui import textures
                    textures.release_later(self._thumbs._textures.pop(key)[0])
                    self._thumbs._used.pop(key, None)
            stamp = now
            stamps[project["id"]] = (time.time(), stamp)
        return self._thumbs.texture(st._device, path, 480) if stamp is not None else None

    def _card(self, st, project: dict, w: float) -> None:
        from imgui_bundle import imgui
        from slangpy.ui import imgui_bundle as bridge
        link, sc = self.link, st.scale
        picture = w * 10 / 16
        h = picture + 88 * sc
        imgui.push_id(project["id"])
        imgui.begin_group()
        p = imgui.get_cursor_screen_pos()
        imgui.set_next_item_allow_overlap()
        clicked = imgui.invisible_button("##card", imgui.ImVec2(w, h))
        hovered = imgui.is_item_hovered()
        draw = imgui.get_window_draw_list()
        end = imgui.ImVec2(p.x + w, p.y + h)
        ticked = project["id"] in self.selected
        draw.add_rect_filled(p, end, _u32(*_hex(0x262A31 if hovered else 0x202329)), 8 * sc)
        tex = self._thumb(st, project)
        corner = imgui.ImVec2(p.x + w, p.y + picture)
        if tex is not None:
            draw.add_image_rounded(bridge.texture_ref(tex[0]), p, corner, imgui.ImVec2(0, 0),
                                   imgui.ImVec2(1, 1), 0xFFFFFFFF, 8 * sc,
                                   imgui.ImDrawFlags_.round_top.value)
        else:
            draw.add_rect_filled(p, corner, _u32(*_hex(0x1A1C21)), 8 * sc,
                                 imgui.ImDrawFlags_.round_top.value)
            imgui.push_font(st.font_regular, st.font_size * 2.4)
            size = imgui.calc_text_size(ICON.IMAGES)
            draw.add_text(imgui.ImVec2(p.x + (w - size.x) / 2, p.y + (picture - size.y) / 2),
                          _u32(*TEXT_FAINT), ICON.IMAGES)
            imgui.pop_font()
        draw.add_rect(p, end, _u32(*(ACCENT if ticked or hovered else _hex(0x30343D))), 8 * sc,
                      (2 if ticked else 1) * sc)
        state, run = project["state"], project.get("run")
        x, y = p.x + 14 * sc, p.y + picture + 10 * sc
        imgui.push_font(st.font_bold, st.font_size * 1.1)
        draw.add_text(imgui.ImVec2(x, y), _u32(*TEXT), _elide_end(project["name"], w - 28 * sc))
        imgui.pop_font()
        y += 24 * sc
        facts = f"{project['photos']:,} photos"
        if project["models"]:
            facts += f",  {project['models']} model{'s' if project['models'] != 1 else ''}"
        draw.add_text(imgui.ImVec2(x, y), _u32(*TEXT_DIM), facts)
        y += 22 * sc
        color = STATE_COLORS.get(state, TEXT_DIM)
        what = {"done": "Done", "queued": "Waiting", "failed": "Failed", "stopped": "Stopped",
                "new": "Not processed"}.get(state, "")
        if project.get("adding"):
            a = project["adding"]
            what, color = f"Adding photos {a['done']}/{a['total'] or '...'}", AMBER
        elif state == "running" and run:
            step = next((s for s in run["steps"] if s["state"] == "running"), None)
            what = f"{step['title']}  {step['fraction'] * 100:.0f}%" if step else "Starting"
            fill = progress_of(run)
            by = p.y + h - 5 * sc
            draw.add_rect_filled(imgui.ImVec2(p.x + 1, by), imgui.ImVec2(end.x - 1, end.y - 1),
                                 _u32(1, 1, 1, 0.07), 3 * sc)
            draw.add_rect_filled(imgui.ImVec2(p.x + 1, by),
                                 imgui.ImVec2(p.x + 1 + (w - 2) * fill, end.y - 1), _u32(*color), 3 * sc)
        draw.add_text(imgui.ImVec2(x, y), _u32(*color), what)
        if project["seconds"]:
            took = clock(project["seconds"])
            size = imgui.calc_text_size(took)
            draw.add_text(imgui.ImVec2(end.x - size.x - 14 * sc, y), _u32(*TEXT_DIM), took)
        if run and state == "failed" and hovered:
            imgui.set_tooltip(run.get("error") or "")
        if imgui.begin_popup_context_item("##menu"):
            self._project_menu(st, project)
            imgui.end_popup()
        imgui.set_cursor_screen_pos(imgui.ImVec2(p.x + 10 * sc, p.y + 10 * sc))
        changed, on = imgui.checkbox("##tick", ticked)
        if changed:
            (self.selected.add if on else self.selected.discard)(project["id"])
        elif clicked and not imgui.is_item_hovered():
            link.open_project(project["id"])
        imgui.set_cursor_screen_pos(imgui.ImVec2(p.x, p.y + h))
        imgui.dummy(imgui.ImVec2(w, 1))
        imgui.end_group()
        imgui.pop_id()

    def _project_menu(self, st, project: dict) -> None:
        from imgui_bundle import imgui
        link = self.link
        if imgui.menu_item_simple(_label(ICON.CUBE, "Open")):
            link.open_project(project["id"])
        if imgui.begin_menu(_label(ICON.PLAY, "Process")):
            for key, title in self._preset_options():
                if imgui.menu_item_simple(title):
                    link.run([project["id"]], key)
            imgui.end_menu()
        if imgui.menu_item_simple(_label(ICON.FOLDER, "Show in folder")):
            link.reveal(project["folder"])
        imgui.separator()
        if imgui.menu_item_simple("Remove from this list"):
            link.call("DELETE", f"/projects/{project['id']}")
        if imgui.menu_item_simple(_label(ICON.TRASH, "Delete project..."), None, False,
                                  project["source"] != "import"):
            self._dialog = {"kind": "confirm", "title": f"Delete {project['name']}?",
                            "body": f"The whole folder goes to the {BIN}, with its photos and models:\n"
                                    f"{project['folder']}\n\nThe original photos it was made from stay.",
                            "button": "Delete",
                            "do": lambda: (link.close_tab(project["id"]),
                                           link.call("DELETE", f"/projects/{project['id']}?files=true"))}

    def _queue(self, st) -> None:
        from imgui_bundle import imgui
        link = self.link
        self._text(st, "Queue", 1.15, bold=True)
        live = [r for r in link.runs if r["state"] == "running"]
        live += [r for r in link.runs if r["state"] == "queued"]
        if not live:
            st._dim("Nothing is running.")
        for run in live:
            imgui.push_id(run["id"])
            imgui.spacing()
            self._state_icon(run["state"])
            imgui.same_line()
            imgui.text_unformatted(_elide_end(run["project_name"], imgui.get_content_region_avail().x - 90 * st.scale))
            imgui.same_line(imgui.get_window_width() - 92 * st.scale)
            if run["state"] == "queued":
                if self._icon_button("ARROW_UP", "up", "Earlier"):
                    link.call("POST", f"/runs/{run['id']}/move", by=-1)
                imgui.same_line()
                if self._icon_button("ARROW_DOWN", "down", "Later"):
                    link.call("POST", f"/runs/{run['id']}/move", by=1)
                imgui.same_line()
            if self._icon_button("STOP", "stop", "Stop"):
                link.call("POST", f"/runs/{run['id']}/stop")
            step = next((s for s in run["steps"] if s["state"] == "running"), None)
            total = clock(sum(seconds_of(s) for s in run["steps"]))
            if step is not None:
                st._dim(f"{step['title']}: {step['detail']}")
                self._bar(progress_of(run), AMBER, 16 * st.scale, f"{step['fraction'] * 100:.0f}%")
                st._dim(f"step {clock(seconds_of(step))}, total {total}", wrap=False)
            else:
                st._dim(run.get("waiting") or "waiting")
            imgui.pop_id()
        done = [r for r in link.runs if r["state"] in ("done", "failed", "stopped")][-4:]
        if done:
            imgui.spacing()
            imgui.separator_text("Finished")
        for run in reversed(done):
            imgui.push_id(run["id"])
            self._state_icon(run["state"])
            imgui.same_line()
            st._dim(f"{run['project_name'][:22]}  {clock(sum(s['seconds'] for s in run['steps']))}", wrap=False)
            self._tip(run.get("error") or "")
            if run["state"] != "done":
                imgui.same_line()
                if self._icon_button("PLAY", "again", "Continue from where it stopped"):
                    link.call("POST", f"/runs/{run['id']}/resume")
            imgui.pop_id()

    def _access(self, st) -> None:
        """Web pages, default folder."""
        from imgui_bundle import imgui
        link, s = self.link, self.link.settings
        imgui.spacing()
        if not s or not st._section("Local network", ICON.NETWORK_WIRED, default_open=False,
                                    summary="on" if s.get("web_on") else "off"):
            return
        st._dim("Other computers on this network can log in, upload photos and run presets. "
                "The connection is not encrypted: keep it inside your network.")
        if not s.get("users"):
            imgui.text_wrapped("Choose a password for the user \"admin\" to turn it on.")
        f = self._form
        imgui.set_next_item_width(-1)
        flags = imgui.InputTextFlags_.password.value
        _, f["pw"] = imgui.input_text_with_hint("##pw", "New password (10 or more)", f.get("pw", ""), flags)
        if f["pw"]:
            imgui.set_next_item_width(-1)
            _, f["pw2"] = imgui.input_text_with_hint("##pw2", "Again", f.get("pw2", ""), flags)
            same = f["pw"] == f.get("pw2") and len(f["pw"]) >= 10
            if st._button("Save password", enabled=same):
                password = f["pw"]
                f["pw"] = f["pw2"] = ""

                def save(client):
                    client.post("/users", name="admin", password=password)
                    self.link.settings = client.get("/settings")
                    self.link.say("Password saved")
                link.ask(save)
        changed, on = imgui.checkbox("Web pages on", bool(s.get("web")))
        if changed:
            link.set(web=on)
        if s.get("web_on"):
            st._colored(ACCENT, s["address"])
            if imgui.is_item_clicked():
                imgui.set_clipboard_text(s["address"])
                link.say("Address copied")
            self._tip("Click to copy")
        elif s.get("web") and s.get("web_error"):
            st._colored(RED, s["web_error"])
        if s.get("web_on") and st._button(_label(ICON.KEY, "New access key for a program")):
            def make(client):
                key = client.post("/keys", name=f"Studio {time.strftime('%Y-%m-%d')}")["key"]
                self._dialog = {"kind": "key", "key": key}
            link.ask(make)
        imgui.spacing()
        st._dim("New projects from the network go to:")
        st._dim(s.get("projects", ""))
        if st._button("Change that folder..."):
            link.pick_folders("Where projects from the network go",
                              lambda p: link.set(projects=p[0]), False, s.get("projects", ""))
        changed, free = imgui.checkbox("Free noise pattern only", bool(s.get("free_noise")))
        if changed:
            link.set(free_noise=free)
        self._tip("The Ultrafast quality uses an NVIDIA noise file whose licence is for "
                  "non-commercial use. Turn this on for paid work.")
        imgui.align_text_to_frame_padding()
        imgui.text_unformatted("GPU API")
        # Only backends this OS can run: gpucheck.ORDER is exactly that list.
        for value, label in (("auto", "Automatic"), ("vulkan", "Vulkan"), ("d3d12", "Direct3D 12"), ("metal", "Metal")):
            if value != "auto" and value not in gpucheck.ORDER:
                continue
            imgui.same_line()
            if imgui.radio_button(f"{label}##gpu_api", s.get("gpu_api", "auto") == value):
                link.set(gpu_api=value)
        self._tip("What the next steps, and Studio from its next start, run on. Both give the same "
                  "results. Automatic: the first that passed a test on this GPU, Vulkan then Direct3D 12.")
        names = self._gpu_names(s.get("gpu_api") if s.get("gpu_api") in ("vulkan", "d3d12", "metal") else gpucheck.ORDER[0])
        if len(names) > 1 or s.get("gpu"):
            current = s.get("gpu") or "Automatic"
            imgui.set_next_item_width(-1)
            if imgui.begin_combo("##gpu", f"GPU: {current}"):
                for name in ["", *names]:
                    if imgui.selectable(name or "Automatic", name == (s.get("gpu") or ""))[0]:
                        link.set(gpu=name)
                imgui.end_combo()
            self._tip("The GPU the next steps, and Studio from its next start, run on. Automatic picks "
                      "a dedicated GPU before an integrated one.")

    def _gpu_names(self, api: str) -> list[str]:
        """The GPUs ``api`` can use, listed once per API."""
        cache = self.__dict__.setdefault("_gpus", {})
        if api not in cache:
            from engine.backend.compute.device import adapters
            cache[api] = list(dict.fromkeys(a.name for a in adapters(api)))
        return cache[api]

    # dialogs

    def ask_new(self, photos: list[str]) -> None:
        s = self.link.settings
        name = Path(photos[0]).name if photos else ""
        self._dialog = {"kind": "new", "name": name, "photos": list(photos), "keep": False,
                        "folder": s.get("last_folder") or s.get("projects", "")}

    def ask_add(self, photos: list[str], chunk: str = "") -> None:
        self._dialog = {"kind": "add", "photos": list(photos), "chunk": chunk or self.chunk, "keep": False}

    def _dialogs(self, st) -> None:
        from imgui_bundle import imgui
        if self._dialog is None and self.link.ask_live():
            self._dialog = {"kind": "live"}
        d = self._dialog
        if d is None:
            return
        name = "###aertak_dialog"
        if not imgui.is_popup_open(name):
            if d.get("opened"):
                self._dialog = None
                return
            imgui.open_popup(name)
            d["opened"] = True
        vp, sc = imgui.get_main_viewport(), st.scale
        imgui.set_next_window_pos(vp.get_center(), imgui.Cond_.appearing.value, imgui.ImVec2(0.5, 0.5))
        imgui.set_next_window_size(imgui.ImVec2(520 * sc, 0))
        W = imgui.WindowFlags_
        if imgui.begin_popup_modal(name, None, W.no_title_bar.value | W.always_auto_resize.value)[0]:
            if getattr(self, f"_dialog_{d['kind']}")(st, d) or imgui.is_key_pressed(imgui.Key.escape):
                imgui.close_current_popup()
                self._dialog = None
            imgui.end_popup()

    def _dialog_live(self, st, _d: dict) -> bool:
        from imgui_bundle import imgui
        link = self.link
        self._text(st, "Free video memory for the training?", 1.3, bold=True)
        imgui.spacing()
        imgui.text_wrapped(f"Programs can use {link.video_gb:.1f} GB of this graphics card. Showing the model while it "
                           "trains takes some of it: without, the training has more room and is less likely to run out.")
        imgui.spacing()
        st._dim("The finished model is shown either way. You can change it under the progress bar.")
        imgui.spacing()
        half = (imgui.get_content_region_avail().x - imgui.get_style().item_spacing.x) / 2
        if st._primary_button("Turn the live view off", width=half):
            link.set_live(False)
            return True
        imgui.same_line()
        if imgui.button("Keep showing it", imgui.ImVec2(half, imgui.get_frame_height() * 1.25)):
            link.set_live(True)
            return True
        if imgui.is_key_pressed(imgui.Key.escape):
            link.live = False  # Until the next start, when it is asked again.
        return False

    def _yes_no(self, st, yes: str, enabled: bool, do, color=ACCENT) -> bool:
        from imgui_bundle import imgui
        imgui.spacing()
        imgui.separator()
        imgui.spacing()
        half = (imgui.get_content_region_avail().x - imgui.get_style().item_spacing.x) / 2
        closing = False
        if st._primary_button(yes, enabled=enabled, width=half, color=color):
            do()
            closing = True
        imgui.same_line()
        if imgui.button("Cancel", imgui.ImVec2(half, imgui.get_frame_height() * 1.25)):
            closing = True
        return closing

    def _photo_list(self, st, d: dict) -> None:
        from imgui_bundle import imgui
        for n, folder in enumerate(list(d["photos"])):
            imgui.push_id(n)
            if self._icon_button("XMARK", "remove", "Not this one"):
                d["photos"].remove(folder)
            imgui.same_line()
            imgui.text_unformatted(_elide_end(Path(folder).name, 400 * st.scale))
            self._tip(folder)
            imgui.pop_id()
        if st._button(_label(ICON.FOLDER_PLUS, "Choose photo folders...")):
            self.link.pick_folders("Choose photo folders", lambda p: d["photos"].extend(
                f for f in p if f not in d["photos"]))
        _, d["keep"] = imgui.checkbox("Leave the photos where they are", d["keep"])
        self._tip("Off: the project gets its own copy. On the same drive that takes no extra space. "
                  "The original photos are never changed.")

    def _dialog_new(self, st, d: dict) -> bool:
        from imgui_bundle import imgui
        self._text(st, "New project", 1.3, bold=True)
        imgui.spacing()
        st._dim("Name")
        imgui.set_next_item_width(-1)
        _, d["name"] = imgui.input_text("##name", d["name"])
        st._dim("Save it in")
        imgui.text_wrapped(d["folder"] or "Choose a folder")
        if st._button(_label(ICON.FOLDER_OPEN, "Choose the folder...")):
            self.link.pick_folders("Where to save the project",
                                   lambda p: d.__setitem__("folder", p[0]), False, d["folder"])
        st._dim("Photos (you can add them later)")
        self._photo_list(st, d)
        if d["name"].strip() and d["folder"]:
            st._dim(f"Makes the folder {Path(d['folder']) / d['name'].strip()}")
        return self._yes_no(st, "Make the project", bool(d["name"].strip() and d["folder"]),
                            lambda: self.link.create(d["name"].strip(), d["folder"], list(d["photos"]), d["keep"]))

    def _dialog_add(self, st, d: dict) -> bool:
        from imgui_bundle import imgui
        self._text(st, "Add photos", 1.3, bold=True)
        imgui.spacing()
        chunks = (self.link.project or {}).get("chunks", [])
        if len(chunks) > 1:
            picked = self._combo("##chunk", d["chunk"] or chunks[0]["id"], [(c["id"], c["name"]) for c in chunks])
            d["chunk"] = picked or d["chunk"]
        self._photo_list(st, d)
        return self._yes_no(st, "Add", bool(d["photos"]),
                            lambda: self.link.add_photos(list(d["photos"]), d["chunk"], d["keep"]))

    def _dialog_confirm(self, st, d: dict) -> bool:
        from imgui_bundle import imgui
        self._text(st, d["title"], 1.2, AMBER, bold=True)
        imgui.spacing()
        imgui.text_wrapped(d["body"])
        return self._yes_no(st, d["button"], True, d["do"], RED)

    def _dialog_name(self, st, d: dict) -> bool:
        from imgui_bundle import imgui
        self._text(st, d["title"], 1.2, bold=True)
        imgui.set_next_item_width(-1)
        _, d["name"] = imgui.input_text("##name", d["name"])
        return self._yes_no(st, "Save", bool(d["name"].strip()), lambda: d["do"](d["name"].strip()))

    def _dialog_preferences(self, st, d: dict) -> bool:
        from imgui_bundle import imgui
        self._text(st, "Preferences", 1.3, bold=True)
        imgui.spacing()
        imgui.text_unformatted("Reconstruction region: aligned points inside")
        imgui.set_next_item_width(-1)
        _, d["points"] = imgui.slider_float("##points", d["points"], 50.0, 100.0, "%.0f%%",
                                            imgui.SliderFlags_.always_clamp.value)
        st._dim("The region starts around the cameras and grows until it holds this many of the aligned "
                "points. Higher covers more ground but takes in blurry edges; lower is tighter and faster. "
                "The default is 90%. It is for new alignments: the regions there are now stay as they are.")
        imgui.spacing()
        _, d["updates"] = imgui.checkbox("Check for updates automatically", d["updates"])
        st._dim("Each time Aertak opens; when a newer version is out, it shows what is new and offers to install it.")
        return self._yes_no(st, "Save", True, lambda: self.link.call(
            "PATCH", "/preferences", region_points=round(d["points"]), update_check=d["updates"]))

    def ask_feedback(self) -> None:
        for shown in (self._feedback or {}).get("pictures", []):
            self._release(shown)
        self._feedback = d = {"kind": "feedback", "title": "", "text": "", "email": "", "logs": True, "machine": True,
             "contents": None, "sending": False, "problem": "", "sent": None, "pictures": [], "adding": 0}
        self._dialog = d

        def contents(client):
            d["contents"] = client.call("GET", "/feedback", timeout=90)  # the GPUs: a few seconds once
        self.link.ask(contents)

    @staticmethod
    def _release(shown: dict) -> None:
        if shown["texture"] is not None:
            from engine.frontend.viewer.ui import textures
            textures.release_later(shown["texture"])
            shown["texture"] = None

    def _attach(self, d: dict, path: Path | None = None) -> None:
        """Add a picture to the feedback: a file, or what is on the clipboard (a screenshot or copied files)."""
        def add() -> None:
            import io

            import numpy as np
            from PIL import Image, ImageGrab

            from aertak import feedback
            try:
                found = [path] if path else ImageGrab.grabclipboard()
                if isinstance(found, Image.Image):
                    found = [found]
                if not found:
                    raise ValueError("There is no picture on the clipboard.")
                for one in found:
                    if len(d["pictures"]) >= feedback.MAX_PICTURES:
                        raise ValueError(f"Up to {feedback.MAX_PICTURES} pictures.")
                    data = feedback.picture(one if isinstance(one, Image.Image) else Path(one).read_bytes())
                    with Image.open(io.BytesIO(data)) as image:
                        small = image.convert("RGBA")
                    small.thumbnail((320, 180))
                    d["pictures"].append({"data": data, "pixels": np.array(small, dtype=np.uint8, order="C"),
                                          "texture": None})
                d["problem"] = ""
            except (OSError, ValueError, NotImplementedError) as error:
                d["problem"] = str(error)
            finally:
                d["adding"] -= 1
        d["adding"] += 1
        threading.Thread(target=add, daemon=True, name="aertak-picture").start()

    def _feedback_pictures(self, st, d: dict) -> None:
        from imgui_bundle import imgui
        from slangpy.ui import imgui_bundle as bridge
        half = (imgui.get_content_region_avail().x - imgui.get_style().item_spacing.x) / 2
        if st._button(_label(ICON.PASTE, "Paste a screenshot"), width=half):
            self._attach(d)
        self._tip("Ctrl+V does the same")
        imgui.same_line()
        if st._button(_label(ICON.IMAGE, "Choose a picture..."), width=half):
            self.link.pick_picture(lambda path: self._attach(d, path))
        if (imgui.get_io().key_ctrl and imgui.is_key_pressed(imgui.Key.v, False)
                and not imgui.get_clipboard_text()):  # text goes to the field being written in
            self._attach(d)
        if d["adding"]:
            st._dim("Adding the picture...")
        h = 72 * st.scale
        for n, shown in enumerate(list(d["pictures"])):
            if shown["texture"] is None:
                import slangpy as spy
                rows, columns = shown["pixels"].shape[:2]
                shown["texture"] = st._device.create_texture(
                    format=spy.Format.rgba8_unorm_srgb, width=columns, height=rows,
                    usage=spy.TextureUsage.shader_resource, data=shown["pixels"], label="feedback picture")
            if n:
                imgui.same_line()
            imgui.push_id(n)
            imgui.begin_group()
            rows, columns = shown["pixels"].shape[:2]
            w = min(h * columns / rows, 108 * st.scale)
            imgui.image(bridge.texture_ref(shown["texture"]), imgui.ImVec2(w, w * rows / columns))
            if imgui.small_button("Remove"):
                d["pictures"].remove(shown)
                self._release(shown)
            imgui.end_group()
            imgui.pop_id()

    def _dialog_feedback(self, st, d: dict) -> bool:
        from imgui_bundle import imgui
        self._text(st, "Feedback", 1.3, bold=True)
        if d["sent"] is not None:
            imgui.spacing()
            imgui.text_wrapped("Thank you: it reached the developer." + (
                " It is on GitHub too, where you can follow it." if d["sent"].get("issue") else ""))
            if d["sent"].get("issue") and st._button(_label(ICON.ARROW_UP_RIGHT_FROM_SQUARE, "Open it on GitHub")):
                import webbrowser
                webbrowser.open(d["sent"]["issue"])
            imgui.spacing()
            return st._primary_button("Close")
        st._dim("A problem, a crash or an idea. It is posted publicly on GitHub, with everything included "
                "below, so others can help too. Only your email stays private.")
        st._dim("Title")
        imgui.set_next_item_width(-1)
        _, d["title"] = imgui.input_text("##title", d["title"])
        st._dim("What happened, or what you would like")
        _, d["text"] = imgui.input_text_multiline("##text", d["text"], imgui.ImVec2(-1, 160 * st.scale))
        self._feedback_pictures(st, d)
        st._dim("Your email, to get an answer (optional, private)")
        imgui.set_next_item_width(-1)
        _, d["email"] = imgui.input_text("##email", d["email"])
        imgui.spacing()
        contents = d["contents"] or {}
        _, d["logs"] = imgui.checkbox("Include the logs of the latest session (with its crash report, if any)", d["logs"])
        if contents.get("logs"):
            self._tip("\n".join(contents["logs"]))
        _, d["machine"] = imgui.checkbox("Include this computer's description", d["machine"])
        if contents.get("machine"):
            self._tip("\n".join(f"{k}: {v}" for k, v in contents["machine"].items()))
        st._dim("Logs hold folder and file names; your account's name is taken out. Hover a box to see what it sends.")
        if contents.get("sender"):
            st._dim(f"Reports from this computer carry the code {contents['sender']}, to keep them together. "
                    "It tells nothing else about you.")
        if d["problem"]:
            self._text(st, d["problem"], 1.0, RED)
        ready = bool(d["title"].strip() and d["text"].strip()) and not d["sending"] and not d["adding"]

        def send():
            d["sending"], d["problem"] = True, ""

            def ask(client):
                try:
                    import base64
                    d["sent"] = client.call("POST", "/feedback", {
                        "pictures": [base64.b64encode(p["data"]).decode() for p in d["pictures"]],
                        "title": d["title"], "description": d["text"], "email": d["email"],
                        "logs": d["logs"], "machine": d["machine"]}, timeout=180)
                except Exception as error:  # noqa: BLE001
                    d["problem"] = str(error)
                finally:
                    d["sending"] = False
            self.link.ask(ask)
        imgui.spacing()
        imgui.separator()
        imgui.spacing()
        half = (imgui.get_content_region_avail().x - imgui.get_style().item_spacing.x) / 2
        if st._primary_button("Sending..." if d["sending"] else "Send", enabled=ready, width=half):
            send()
        imgui.same_line()
        return imgui.button("Cancel", imgui.ImVec2(half, imgui.get_frame_height() * 1.25))

    def _dialog_key(self, st, d: dict) -> bool:
        from imgui_bundle import imgui
        self._text(st, "Access key", 1.2, bold=True)
        imgui.text_wrapped("Copy it now: it is not shown again. A program sends it as "
                           "\"Authorization: Bearer <key>\".")
        imgui.set_next_item_width(-1)
        imgui.input_text("##key", d["key"], imgui.InputTextFlags_.read_only.value)
        return self._yes_no(st, "Copy and close", True, lambda: imgui.set_clipboard_text(d["key"]))

    # menus and tabs

    def file_menu(self, st) -> None:
        from imgui_bundle import imgui
        link = self.link
        if imgui.menu_item_simple(_label(ICON.TABLE_CELLS_LARGE, "All projects")):
            link.explorer()
        if imgui.menu_item_simple(_label(ICON.PLUS, "New project...")):
            self.ask_new([])
        if imgui.menu_item_simple(_label(ICON.FOLDER_OPEN, "Open...")):
            link.pick_file()
        imgui.separator()
        if imgui.menu_item_simple(_label(ICON.GEAR, "Preferences..."), None, False, bool(link.settings)):
            def ask(client):
                found = client.get("/preferences")
                self._dialog = {"kind": "preferences", "points": float(found["region_points"]),
                                "updates": bool(found.get("update_check", True))}
            link.ask(ask)
        imgui.separator()

    def tabs(self, st) -> None:
        from imgui_bundle import imgui
        link, sc = self.link, st.scale
        names = {p["id"]: p for p in link.projects}
        imgui.dummy(imgui.ImVec2(10 * sc, 0))

        def tab(text: str, on: bool, key: str) -> bool:
            imgui.push_style_color(imgui.Col_.text.value, _u32(*(TEXT if on else TEXT_DIM)))
            imgui.push_style_color(imgui.Col_.button.value, _u32(*_hex(0x2F343E)) if on else 0)
            clicked = imgui.button(f"{text}###tab_{key}")
            imgui.pop_style_color(2)
            return clicked

        if tab(_label(ICON.TABLE_CELLS_LARGE, "Projects"), link.page == "explorer", "all"):
            link.explorer()
        for pid in list(link.open_tabs):
            p = names.get(pid)
            text = _elide_end(p["name"], 150 * sc) if p else "..."
            if p and p["state"] == "running" and p.get("run"):
                text += f"  {progress_of(p['run']) * 100:.0f}%"
            if tab(text, link.page == "project" and pid == link.project_id, pid):
                link.open_project(pid)
            imgui.same_line(0, 0)
            imgui.push_style_color(imgui.Col_.button.value, 0)
            imgui.push_style_color(imgui.Col_.text.value, _u32(*TEXT_FAINT))
            if imgui.button(f"{ICON.XMARK or 'x'}##close_{pid}"):
                link.close_tab(pid)
            imgui.pop_style_color(2)
            self._tip("Close the tab; what runs goes on")
        if link.page == "classic":
            tab("Viewer", True, "classic")

    def about(self, st) -> None:
        from imgui_bundle import imgui
        imgui.text_unformatted(f"Version {__version__}. Drone photos to 3D models and orthophotos.")
        for tool in self.link.tools:
            st._dim(f"{tool['title']}: {tool['licence']}", wrap=False)

    # a project

    def panel(self, st, view) -> None:
        from imgui_bundle import imgui
        link, project = self.link, self.link.project
        half = (imgui.get_content_region_avail().x - imgui.get_style().item_spacing.x) / 2
        for k, (key, icon, title) in enumerate((("process", ICON.GEARS, "Process"),
                                                ("objects", ICON.SITEMAP, "Objects"))):
            if k:
                imgui.same_line()
            on = self.view == key
            imgui.push_style_color(imgui.Col_.button.value, _u32(*(ACCENT[:3] if on else _hex(0x2A2E36)[:3]), 0.9))
            if imgui.button(f"{_label(icon, title)}##view_{key}", imgui.ImVec2(half, imgui.get_frame_height() * 1.15)):
                self.view = key
            imgui.pop_style_color()
        imgui.spacing()
        if project is None:
            st._dim(link.problem or "Opening the project...")
            return
        self._text(st, _elide_end(project["name"], imgui.get_content_region_avail().x / 1.35), 1.35, bold=True)
        self._tip(project["folder"])
        if view.activity.active:
            st._dim(view.activity.caption())
        chunks = project["chunks"]
        if self.chunk not in [c["id"] for c in chunks]:
            self.chunk = chunks[0]["id"]
        if self.view == "process":
            self._process(st, project)
        else:
            self._objects(st, project)
        imgui.spacing()
        imgui.separator_text("Viewer tools")

    def _load_steps(self) -> None:
        """Fill the steps from the chosen preset."""
        link = self.link
        self.preset = self.preset or link.default_preset
        chosen = self._preset(self.preset)
        if chosen is None or self._steps_for == self.preset:
            return
        self._steps_for, self.edited = self.preset, False
        given = {}
        tools = {t["name"]: t for t in link.tools}
        for s in chosen["steps"]:
            if s["tool"] in tools:
                given[tools[s["tool"]]["step"]] = s
        self.steps = {}
        for step in STEPS:
            of = [t for t in link.tools if t["step"] == step]
            if not of:
                continue
            s = given.get(step)
            name = s["tool"] if s else next((t["name"] for t in of if t["name"] in ("gps", "perfgs")),
                                            of[0]["name"])
            self.steps[step] = {"on": s is not None, "tool": name,
                                "settings": {**{x["key"]: x["default"] for x in tools[name]["settings"]},
                                             **(s["settings"] if s else {})}}

    def _process(self, st, project: dict) -> None:
        from imgui_bundle import imgui
        link, sc = self.link, st.scale
        chunk = next(c for c in project["chunks"] if c["id"] == self.chunk)
        if len(project["chunks"]) > 1:
            picked = self._combo("##chunk", self.chunk, [(c["id"], c["name"]) for c in project["chunks"]])
            self.chunk = picked or self.chunk
        adding = chunk.get("adding")
        if adding:
            st._dim(f"Adding {adding['folder']}")
            self._bar(adding["done"] / max(1, adding["total"]), AMBER, 18 * sc,
                      f"{adding['done']} / {adding['total']}")
        elif chunk.get("problem"):
            st._colored(RED, chunk["problem"])
        imgui.align_text_to_frame_padding()
        imgui.text_unformatted(_label(ICON.IMAGES, f"{chunk['count']:,} photos"))
        imgui.same_line(imgui.get_window_width() - 140 * sc)
        if imgui.button(_label(ICON.PLUS, "Add photos")):
            self.ask_add([], self.chunk)
        imgui.spacing()
        self._load_steps()
        run = link.live_run()
        chosen = self._preset(self.preset)
        picked = self._combo("##preset", self.preset, self._preset_options())
        if picked:
            self.preset, self._steps_for = picked, ""
            self._load_steps()
        if chosen is not None:
            st._dim("Changed from the preset." if self.edited else chosen["about"])
        imgui.spacing()
        aligned = any(i["kind"] != MODEL and i["state"] == "done" for i in chunk["items"])
        target = self._target(chunk)
        for step, s in self.steps.items():
            self._step_row(st, project, step, s, chunk, aligned, target)
        models = [i for i in chunk["items"] if i["kind"] == MODEL]
        if target is not None and len(models) > 1:
            st._dim(f"Refine, orthophoto and surface model start from {target['name']}. "
                    "Click another model in Objects to change it.")
        if self._no_gps(chunk, target):
            st._dim("These photos have no GPS: the orthophoto and the surface model are level but not "
                    "georeferenced, and are measured in the model's own units, not metres.")
        if aligned and self.steps.get("align", {}).get("on"):
            _, self.realign = imgui.checkbox("Align again", self.realign)
            self._tip("The photos are already aligned, so this step is skipped. Tick to align them again; "
                      "the old alignment stays.")
        imgui.spacing()
        if run is not None:
            if st._primary_button(_label(ICON.STOP, "Stop"), color=RED):
                link.call("POST", f"/runs/{run['id']}/stop")
        else:
            steps = [{"tool": s["tool"], "settings": s["settings"]} for s in self.steps.values() if s["on"]]
            if st._primary_button(_label(ICON.PLAY, "Start the ticked steps"), color=GREEN, enabled=bool(
                    steps and (chunk["count"] or aligned) and link.connected)):
                link.run([project["id"]], "" if self.edited else self.preset, steps, self.chunk,
                         self._source(chunk), self.realign)
                self.realign = False
            if self.edited and st._button(_label(ICON.FLOPPY_DISK, "Save as a preset...")):
                def save(name: str) -> None:
                    def send(client):
                        self.preset = client.post("/presets", title=name, steps=steps)["name"]
                        self._steps_for = ""
                        link.reload()
                    link.ask(send)
                self._dialog = {"kind": "name", "title": "Name of the preset", "name": "", "do": save}
        self._progress(st)
        self._log(st)

    def _source(self, chunk: dict) -> str:
        """The model the ticked steps start from, when they start from one."""
        on = [k for k, s in self.steps.items() if s["on"]]
        if "train" in on or not on or on == ["align"]:
            return ""
        target = self._target(chunk)
        return target["id"] if target else ""

    def _no_gps(self, chunk: dict, model: dict | None) -> bool:
        """Whether the alignment of ``model``, else the chunk's, is in no coordinate system."""
        align = self.link.find(chunk["id"], (model or {}).get("alignment") or chunk["base"]["alignment"])
        return bool(align) and align.get("crs") == "local"

    def _target(self, chunk: dict) -> dict | None:
        """The model a step starts from: the one shown, else the best."""
        shown = self.link.shown
        found = self.link.find(chunk["id"], shown[2]) if shown[1] == chunk["id"] else None
        if found is None or found["kind"] != MODEL or found["state"] != "done":
            found = self.link.find(chunk["id"], chunk["base"]["model"])
        return found

    def _run_step(self, project: dict, chunk: dict, step: str) -> None:
        """Start one step by itself."""
        link, s = self.link, self.steps[step]
        source = ""
        if step == "train":
            shown = link.find(chunk["id"], link.shown[2]) if link.shown[1] == chunk["id"] else None
            if not chunk["steps"]["align"]["busy"]:
                own = shown and shown["kind"] != MODEL and shown["state"] == "done"
                source = shown["id"] if own else chunk["base"]["alignment"]
        elif step != "align":
            target = self._target(chunk)
            source = target["id"] if target else ""
        link.run([project["id"]], "", [{"tool": s["tool"], "settings": s["settings"]}], chunk["id"], source,
                 step == "align")

    def _step_row(self, st, project: dict, step: str, s: dict, chunk: dict, aligned: bool,
                  target: dict | None) -> None:
        """One step: in the batch or not, its settings, and a button that runs it by itself."""
        from imgui_bundle import imgui
        link, sc = self.link, st.scale
        of = [t for t in link.tools if t["step"] == step]
        tool = next(t for t in of if t["name"] == s["tool"])
        imgui.push_id(step)
        changed, s["on"] = imgui.checkbox("##on", s["on"])
        self.edited |= changed
        imgui.same_line()
        flags = imgui.TreeNodeFlags_.span_avail_width.value | imgui.TreeNodeFlags_.allow_overlap.value
        imgui.push_style_color(imgui.Col_.text.value, _u32(*(TEXT if s["on"] else TEXT_DIM)))
        p = imgui.get_cursor_screen_pos()
        left, wide, button = imgui.get_cursor_pos_x(), imgui.get_content_region_avail().x, 78 * sc
        opened = imgui.tree_node_ex(f"{STEP_TITLES[step]}##{step}", flags)
        imgui.pop_style_color()
        made = {"align": aligned, "train": target is not None, "refine": bool(target and target.get("refined_from")),
                "ortho": "ortho" in (target or {}).get("made", ()), "dsm": "dsm" in (target or {}).get("made", ())}[step]
        note = ICON.CHECK if made else settings_text(tool, s["settings"])
        size = imgui.calc_text_size(note)
        imgui.get_window_draw_list().add_text(
            imgui.ImVec2(p.x + wide - button - size.x - 8 * sc, p.y + imgui.get_style().frame_padding.y),
            _u32(*(GREEN if made else TEXT_DIM)), note)
        may = chunk["steps"].get(step, {"why": "", "busy": ""})
        imgui.same_line(left + wide - button)
        imgui.begin_disabled(bool(may["why"] or may["busy"] or tool["missing"]) or not link.connected)
        words = {"running": "Running", "queued": "Waiting"}.get(may["busy"]) or _label(ICON.PLAY, "Run")
        if imgui.button(f"{words}###run", imgui.ImVec2(button, 0)):
            self._run_step(project, chunk, step)
        imgui.end_disabled()
        what = f" on {target['name']}" if target and step not in ("align", "train") else ""
        self._tip(may["why"].capitalize() if may["why"] else {
            "align": "Align the photos again" if aligned else "Align the photos",
            "train": "Train a new model"}.get(step, f"{STEP_TITLES[step]}{what}") + ", only this step")
        if opened:
            if tool["missing"]:
                st._colored(RED, tool["missing"])
            if len(of) > 1:
                picked = self._combo("##tool", s["tool"], [(t["name"], t["title"]) for t in of])
                if picked and picked != s["tool"]:
                    s["tool"], self.edited = picked, True
                    tool = next(t for t in of if t["name"] == picked)
                    s["settings"] = {x["key"]: x["default"] for x in tool["settings"]}
            st._dim(tool["about"])
            for x in [x for x in tool["settings"] if not x["advanced"]] + [
                    x for x in tool["settings"] if x["advanced"]]:
                self._setting(st, x, s["settings"])
            imgui.tree_pop()
        imgui.pop_id()

    def _setting(self, st, x: dict, values: dict) -> None:
        from imgui_bundle import imgui
        key, value = x["key"], values.get(x["key"], x["default"])
        st._dim(x["title"], wrap=False)
        self._tip(x["about"])
        imgui.set_next_item_width(-1)
        new = value
        if x["kind"] == "choice":
            names = x["names"] or [str(c) for c in x["choices"]]
            picked = self._combo(f"##{key}", str(value), list(zip(map(str, x["choices"]), names)))
            if picked:
                new = next(c for c in x["choices"] if str(c) == picked)
        elif x["kind"] == "bool":
            new = imgui.checkbox(f"##{key}", bool(value))[1]
        elif x["kind"] == "int" and x.get("slider"):
            low, high = int(x["minimum"]), int(x["maximum"])
            names = x.get("names") or ()
            at = min(max(int(value), low), high)
            label = names[at - low] if at - low < len(names) else "%d"
            new = imgui.slider_int(f"##{key}", at, low, high, label)[1]
        elif x["kind"] == "int":
            new = imgui.input_int(f"##{key}", int(value), 0)[1]
        elif x["kind"] == "float":
            new = imgui.input_float(f"##{key}", float(value), 0.0, 0.0, "%.2f")[1]
        else:
            new = imgui.input_text(f"##{key}", str(value))[1]
        if new != value:
            values[key] = new
            self.edited = True

    def _progress(self, st) -> None:
        """The steps of the present or last run, with the time of each and the total so far."""
        from imgui_bundle import imgui
        link, sc = self.link, st.scale
        run = link.last_run()
        if run is None:
            return
        imgui.spacing()
        title = (self._preset(run["preset"]) or {}).get("title") or (
            run["steps"][0]["title"] if len(run["steps"]) == 1 else "Custom")
        imgui.separator_text(f"{title}: {run['state'] if run['state'] != 'queued' else 'waiting'}")
        if run.get("waiting"):
            st._dim(run["waiting"])
        more = sum(r["state"] == "queued" and r is not run for r in link.runs if r["project"] == run["project"])
        if more:
            st._dim(f"{more} more waiting")
        total = 0.0
        for s in run["steps"]:
            took = seconds_of(s)
            total += took
            self._state_icon(s["state"])
            imgui.same_line()
            imgui.text_unformatted(s["title"])
            if took:
                text = clock(took)
                imgui.same_line(imgui.get_window_width() - imgui.calc_text_size(text).x - 24 * sc)
                st._dim(text, wrap=False)
            if s["state"] == "running":
                detail = f"{s['fraction'] * 100:.0f}%"
                if s.get("rate"):
                    detail += f"   {s['rate']:.0f} it/s"
                self._bar(s["fraction"], AMBER, 18 * sc, detail)
                st._dim(s["detail"])
                if s["step"] == "align":
                    self._phases(st, s)
                elif s.get("splats"):
                    st._dim(f"{format_count(s['splats'])} splats", wrap=False)
        self._text(st, f"Total so far: {clock(total)}" if run["state"] in ("running", "queued")
                   else f"Total: {clock(total)}", bold=True)
        if run["state"] in ("failed", "stopped"):
            if run["error"]:
                st._colored(RED, run["error"])
            if link.live_run() is None and st._button(_label(ICON.PLAY, "Continue from there")):
                link.call("POST", f"/runs/{run['id']}/resume")
        running = run["state"] == "running"
        if running and any(s["state"] == "running" and s["step"] in ("train", "refine") for s in run["steps"]):
            changed, on = imgui.checkbox("Show the model while it trains", bool(link.live and link.follow))
            if changed:
                link.set_live(on)
                link.follow = link.follow or on
            self._tip("It takes video memory: untick it on a small graphics card.")

    def _phases(self, st, s: dict) -> None:
        from engine.survey.status import phases
        done = s.get("timings") or {}
        for stage, title, _ in phases(s.get("aligner", "gps")):
            if stage in done:
                st._dim(f"    {title}: {clock(done[stage])}", wrap=False)
            elif stage == s.get("stage"):
                st._colored(AMBER, f"    {title}", wrap=False)

    def _log(self, st) -> None:
        from imgui_bundle import imgui
        link = self.link
        if not link.log_text or not st._section("Log", ICON.TERMINAL, default_open=False):
            return
        imgui.push_font(st.font_mono, st.font_size * 0.9)
        imgui.push_style_color(imgui.Col_.child_bg.value, _u32(*_hex(0x141519)))
        if imgui.begin_child("##runlog", imgui.ImVec2(0, 220 * st.scale), imgui.ChildFlags_.borders.value,
                             imgui.WindowFlags_.horizontal_scrollbar.value):
            imgui.text_unformatted(link.log_text[-12000:])
            if len(link.log_text) != self._log_len:
                self._log_len = len(link.log_text)
                imgui.set_scroll_here_y(1.0)
        imgui.end_child()
        imgui.pop_style_color()
        imgui.pop_font()
        if st._button(_label(ICON.COPY, "Copy the log")):
            imgui.set_clipboard_text(link.log_text)

    def _objects(self, st, project: dict) -> None:
        from imgui_bundle import imgui
        link = self.link
        T = imgui.TreeNodeFlags_
        base = T.span_avail_width.value | T.open_on_arrow.value
        for chunk in project["chunks"]:
            imgui.push_id(chunk["id"])
            opened = imgui.tree_node_ex(_label(ICON.BOX, chunk["name"]), base | T.default_open.value)
            if imgui.begin_popup_context_item("##chunk"):
                self._chunk_menu(project, chunk)
                imgui.end_popup()
            if opened:
                self._photos_node(st, project, chunk, base)
                for item in [i for i in chunk["items"] if i["kind"] != MODEL]:
                    self._alignment_node(st, project, chunk, item, base)
                for item in [i for i in chunk["items"] if i["kind"] == MODEL]:
                    self._model_node(st, project, chunk, item, base)
                imgui.tree_pop()
            imgui.pop_id()
        imgui.spacing()
        if st._button(_label(ICON.PLUS, "Add a chunk")):
            link.call("POST", f"/projects/{project['id']}/chunks", name="")
        self._tip("A chunk holds its own photos: use another one for a separate flight or date.")
        self._details(st)

    def _photos_node(self, st, project, chunk, base) -> None:
        from imgui_bundle import imgui
        opened = imgui.tree_node_ex(_label(ICON.IMAGES, f"Photos ({chunk['count']:,})"), base)
        if imgui.is_item_clicked() and not imgui.is_item_toggled_open():
            self.chunk, self.flat.mode = chunk["id"], "photos"
        if opened:
            for p in chunk["photos"]:
                st._dim(f"{Path(p['folder']).name}  ({p['count']:,})", wrap=False)
                self._tip(p.get("from") or p["folder"])
            if st._button(_label(ICON.PLUS, "Add photos")):
                self.ask_add([], chunk["id"])
            imgui.tree_pop()

    def _row(self, st, item: dict, icon: str, text: str, base: int, leaf: bool = False) -> bool:
        """A tree row for an alignment or a model; a click shows it."""
        from imgui_bundle import imgui
        link = self.link
        on = link.shown[1:] == (item["chunk"], item["id"])
        flags = base | (imgui.TreeNodeFlags_.selected.value if on else 0)
        if leaf:
            flags |= imgui.TreeNodeFlags_.leaf.value
        color = TEXT if item["state"] == "done" else STATE_COLORS.get(item["state"], TEXT_DIM)
        imgui.push_style_color(imgui.Col_.text.value, _u32(*color))
        opened = imgui.tree_node_ex(f"{_label(icon, text)}###{item['id']}", flags)
        imgui.pop_style_color()
        if imgui.is_item_clicked() and not imgui.is_item_toggled_open():
            if item["state"] == "done":
                link.show(item["chunk"], item["id"])
                if item["kind"] != MODEL or self.flat.mode == "photos":
                    self.flat.mode = "3d"
                live = link.live_run()
                link.follow = live is None or live["state"] != "running"
        return opened

    def _alignment_node(self, st, project, chunk, item, base) -> None:
        from imgui_bundle import imgui
        link = self.link
        text = item["name"]
        if item.get("registered"):
            text += f"  ({item['registered']:,} of {item['photos']:,})"
        elif item["state"] != "done":
            text += f"  {item['state']}"
        opened = self._row(st, item, ICON.CAMERA, text, base)
        if imgui.begin_popup_context_item(f"##a{item['id']}"):
            self._item_menu(st, project, chunk, item)
            imgui.end_popup()
        if opened:
            shown = link.shown[1:] == (chunk["id"], item["id"]) or any(
                i["id"] == link.shown[2] and i.get("alignment") == item["id"] for i in chunk["items"])
            count = item.get("tiles") or 0
            if not count:
                st._dim("One tile: the photos train together.", wrap=False)
            for k in range(count):
                on = shown and self._tile == k
                name = f"Tile {k + 1}"
                if shown and k < len(link.tiles):
                    name += f"  ({link.tiles[k]['photos']:,} photos)"
                if imgui.selectable(f"{_label(ICON.VECTOR_SQUARE, name)}##tile{k}", on)[0]:
                    if not shown:
                        link.show(chunk["id"], item["id"])
                    self._tile = -1 if on else k
                    if self._tile >= 0:
                        self._zoom_tile(st)
            imgui.tree_pop()

    def _model_node(self, st, project, chunk, item, base) -> None:
        from imgui_bundle import imgui
        link = self.link
        text = item["name"]
        if item["star"]:
            text += f"  {ICON.STAR}"
        if item["state"] != "done":
            text += f"  {item['state']}"
        elif item.get("splats"):
            text += f"  {format_count(item['splats'])}"
        opened = self._row(st, item, ICON.CUBES, text, base, not item.get("files"))
        if imgui.begin_popup_context_item(f"##m{item['id']}"):
            self._item_menu(st, project, chunk, item)
            imgui.end_popup()
        if opened:
            for f in item.get("files", []):
                icon = ICON.MOUNTAIN if "dsm" in f else ICON.MAP
                if imgui.selectable(f"{_label(icon, f)}##{f}", False)[0]:
                    link.show(chunk["id"], item["id"])
                    self.flat.mode = "surface" if "dsm" in f else "orthophoto"
                self._tip("Show it. Right-click: its folder")
                if imgui.is_item_clicked(imgui.MouseButton_.right):
                    link.reveal(item["products"])
            imgui.tree_pop()

    def _chunk_menu(self, project, chunk) -> None:
        from imgui_bundle import imgui
        link, path = self.link, f"/projects/{project['id']}/chunks/{chunk['id']}"
        if imgui.menu_item_simple("Add photos..."):
            self.ask_add([], chunk["id"])
        if imgui.menu_item_simple("Process this chunk"):
            self.chunk, self.view = chunk["id"], "process"
        if imgui.menu_item_simple("Rename..."):
            self._dialog = {"kind": "name", "title": "Rename the chunk", "name": chunk["name"],
                            "do": lambda name: link.call("PATCH", path, name=name)}
        if imgui.menu_item_simple("Delete...", None, False, len(project["chunks"]) > 1):
            self._dialog = {"kind": "confirm", "title": f"Delete {chunk['name']}?", "button": "Delete",
                            "body": f"Its alignments and models go to the {BIN}.",
                            "do": lambda: link.call("DELETE", path)}

    def _item_menu(self, st, project, chunk, item) -> None:
        from imgui_bundle import imgui
        link = self.link
        path = f"/projects/{project['id']}/items/{chunk['id']}/{item['id']}"
        done = item["state"] == "done"

        def run(tool: str, settings: dict) -> None:
            link.run([project["id"]], "", [{"tool": tool, "settings": settings}], chunk["id"], item["id"])

        if imgui.menu_item_simple("Show", None, False, done):
            link.show(chunk["id"], item["id"])
        if item["kind"] == MODEL:
            others = link.shown[2] and link.shown[2] != item["id"]
            if imgui.menu_item_simple("Compare with the one shown", None, False, bool(done and others)):
                link.compare(chunk["id"], item["id"])
            if imgui.menu_item_simple("Stop comparing"):
                link.stop_compare()
            imgui.separator()
            if imgui.menu_item_simple("Remove the star" if item["star"] else "Mark as the best"):
                link.call("PATCH", path, star=not item["star"])
            if imgui.menu_item_simple("Refine details (makes a new model)", None, False, done):
                run("refine", {})
            for tool, words in (("ortho", "Make the orthophoto"), ("dsm", "Make the surface model")):
                if imgui.begin_menu(words, done):
                    for key, title in (("standard", "Standard"), ("full", "Full detail")):
                        if imgui.menu_item_simple(title):
                            run(tool, {"detail": key})
                    imgui.end_menu()
            if imgui.menu_item_simple("Export...", None, False, done):
                link.pick_folders("Copy the model to", lambda p: link.export(item, p[0]), False)
        else:
            if imgui.begin_menu("Train a model on it", done):
                for key, title in (("ultrafast", "Ultrafast"), ("balanced", "Balanced"),
                                   ("quality", "Quality"), ("quality+", "Quality+")):
                    if imgui.menu_item_simple(title):
                        run("perfgs", {"quality": key})
                imgui.end_menu()
        imgui.separator()
        if imgui.menu_item_simple("Rename..."):
            self._dialog = {"kind": "name", "title": "Rename", "name": item["name"],
                            "do": lambda name: link.call("PATCH", path, name=name)}
        if imgui.menu_item_simple("Show in folder"):
            link.reveal(item["folder"])
        if imgui.menu_item_simple("Delete..."):
            self._dialog = {"kind": "confirm", "title": f"Delete {item['name']}?", "button": "Delete",
                            "body": f"It goes to the {BIN}:\n{item['folder']}",
                            "do": lambda: link.call("DELETE", path)}

    def _details(self, st) -> None:
        """Facts about what is shown."""
        from imgui_bundle import imgui
        link = self.link
        item = link.find(link.shown[1], link.shown[2])
        if item is None:
            return
        imgui.spacing()
        imgui.separator_text(item["name"])
        preset = self._preset(item.get("preset", ""))
        rows = [("Preset", preset["title"] if preset else ("" if item["kind"] != MODEL else "Custom")),
                ("Splats", f"{item['splats']:,}" if item.get("splats") else ""),
                ("Photos", f"{item['registered']:,} of {item['photos']:,} placed" if item.get("registered") else ""),
                ("Refined from", item.get("refined_from", "")), ("Alignment", item.get("alignment", "")),
                ("Coordinates", "None (no GPS)" if item.get("crs") == "local" else item.get("crs", ""))]
        total = 0.0
        for s in item.get("steps", []):
            total += s.get("seconds", 0.0)
            rows.append((STEP_TITLES.get(s["step"], s["step"]), clock(s["seconds"]) if s.get("seconds") else ""))
        if total:
            rows.append(("Total time", clock(total)))
        st._kv_table("details", rows)

    # in the viewport

    def _tile_box(self, st):
        """(corners of the chosen tile on the ground) or None."""
        import numpy as np
        link = self.link
        survey = st.scene_tools.ws.survey if st.scene_tools is not None else None
        if not 0 <= self._tile < len(link.tiles) or survey is None:
            return None
        tile = link.tiles[self._tile]
        eyes = survey.cameras()[0]
        if not len(eyes):
            return None
        lo, hi = eyes[:, :2].min(axis=0) - 20.0, eyes[:, :2].max(axis=0) + 20.0
        x0, y0 = np.maximum(np.asarray(tile["lo"], float), lo)
        x1, y1 = np.minimum(np.asarray(tile["hi"], float), hi)
        z = float((survey.engine.result.get("zrange") or [0.0, 0.0])[0])
        return np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])

    def _zoom_tile(self, st) -> None:
        import numpy as np

        from engine.frontend.project import SavedView
        box = self._tile_box(st)
        if box is None:
            return
        centre, size = box.mean(axis=0), float(np.linalg.norm(box[2] - box[0]))
        forward = np.array([0.0, 0.5, -0.866])
        eye = centre - forward * size * 1.1
        st.scene_tools.ws.go_to(SavedView("tile", tuple(eye), tuple(forward), (0.0, -0.866, -0.5),
                                          size * 1.1, st._rig.fovy))

    def overlays(self, st, info) -> None:
        import math

        import numpy as np
        from imgui_bundle import imgui
        if not self.link.active or not info.has_data:
            return
        box = self._tile_box(st)
        if box is None:
            return
        cam, vp = st._rig.cam, st.viewport
        pts = np.concatenate([a + (b - a) * np.linspace(0, 1, 24, endpoint=False)[:, None]
                              for a, b in zip(box, np.roll(box, -1, axis=0))])
        d = pts - np.asarray(cam.eye, dtype=np.float64)
        z = d @ np.asarray(cam.forward)
        half = math.tan(math.radians(st._rig.fovy) * 0.5)
        ok = z > 1e-3
        z = np.where(ok, z, 1.0)
        x = vp.x + ((d @ np.asarray(cam.right)) / (z * half * vp.w / vp.h) + 1.0) * 0.5 * vp.w
        y = vp.y + ((d @ np.asarray(cam.up)) / (z * half) + 1.0) * 0.5 * vp.h
        draw = imgui.get_background_draw_list()
        draw.push_clip_rect(imgui.ImVec2(vp.x, vp.y), imgui.ImVec2(vp.x + vp.w, vp.y + vp.h))
        for i in range(len(pts)):
            j = (i + 1) % len(pts)
            if ok[i] and ok[j]:
                draw.add_line(imgui.ImVec2(float(x[i]), float(y[i])), imgui.ImVec2(float(x[j]), float(y[j])),
                              _u32(*AMBER, 0.9), 2.0 * st.scale)
        draw.pop_clip_rect()

