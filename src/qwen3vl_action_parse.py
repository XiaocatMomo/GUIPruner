import re

_REQUIRED_KEYS = {
    "aitw": {
        4: ["click_point"],
        3: ["typed_text"],
    },
    "androidcontrol": {
        4: ["click_point"],
        11: ["click_point"],
        3: ["typed_text"],
        7: ["app_name"],
    },
    "mind2web": {
        4: ["click_point"],
        2: ["click_point", "value"],
        3: ["click_point", "value"],
    },
    "odyssey": {
        4: ["click_point"],
        12: ["click_point"],
        3: ["typed_text"],
    },
}

_NAME_TO_TYPE = {
    "aitw": {
        "click": 4,
        "type": 3,
        "scroll_down": 0,
        "scroll_up": 1,
        "scroll_left": 8,
        "scroll_right": 9,
        "navigate_back": 5,
        "navigate_home": 6,
        "press_enter": 7,
        "task_complete": 10,
        "task_impossible": 11,
    },
    "androidcontrol": {
        "click": 4,
        "long_press": 11,
        "type": 3,
        "scroll_down": 0,
        "scroll_up": 1,
        "scroll_left": 8,
        "scroll_right": 9,
        "wait": 2,
        "navigate_back": 5,
        "navigate_home": 6,
        "open_app": 7,
        "task_complete": 10,
    },
    "mind2web": {
        "click": 4,
        "type": 3,
        "select": 2,
    },
    "odyssey": {
        "click": 4,
        "long_press": 12,
        "type": 3,
        "scroll_down": 0,
        "scroll_up": 1,
        "scroll_left": 8,
        "scroll_right": 9,
        "navigate_back": 5,
        "navigate_home": 6,
        "recent_apps": 2,
        "task_complete": 10,
        "task_impossible": 11,
    },
}

_NAME_ALIASES = {
    "click": "click",
    "tap": "click",
    "press": "click",
    "touch": "click",
    "double_click": "click",
    "long_press": "long_press",
    "longpress": "long_press",
    "long_click": "long_press",
    "long_tap": "long_press",
    "type": "type",
    "input": "type",
    "input_text": "type",
    "enter_text": "type",
    "write": "type",
    "text": "type",
    "select": "select",
    "back": "navigate_back",
    "navigate_back": "navigate_back",
    "press_back": "navigate_back",
    "system_back": "navigate_back",
    "go_back": "navigate_back",
    "home": "navigate_home",
    "navigate_home": "navigate_home",
    "press_home": "navigate_home",
    "go_home": "navigate_home",
    "enter": "press_enter",
    "press_enter": "press_enter",
    "keyboard_enter": "press_enter",
    "open_app": "open_app",
    "open": "open_app",
    "open_application": "open_app",
    "launch": "open_app",
    "launch_app": "open_app",
    "recent_apps": "recent_apps",
    "recent": "recent_apps",
    "recents": "recent_apps",
    "app_switch": "recent_apps",
    "appselect": "recent_apps",
    "overview": "recent_apps",
    "wait": "wait",
    "task_complete": "task_complete",
    "complete": "task_complete",
    "completed": "task_complete",
    "finish": "task_complete",
    "finished": "task_complete",
    "done": "task_complete",
    "terminate": "task_complete",
    "status_complete": "task_complete",
    "answer": "task_complete",
    "task_impossible": "task_impossible",
    "impossible": "task_impossible",
    "incomplete": "task_impossible",
    "infeasible": "task_impossible",
    "cannot": "task_impossible",
    "unable": "task_impossible",
}

_JUNK_MARKERS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|e")


def _strip_junk(text):
    cut = len(text)
    for m in _JUNK_MARKERS:
        i = text.find(m)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]


def _first_json_object(text):
    start = text.find("{")
    while start != -1:
        depth = 0
        for j in range(start, len(text)):
            c = text[j]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return text[start : j + 1]
        start = text.find("{", start + 1)
    return None


def _find_scope(text):
    candidate = _first_json_object(text)
    while candidate is not None:
        if "action" in candidate:
            return candidate
        nxt = text.find("{", text.find(candidate) + 1)
        candidate = _first_json_object(text[nxt:]) if nxt != -1 else None
    return None


def _norm_name(s):
    return s.strip().lower().replace(" ", "_").replace("-", "_")


def _resolve_scroll(text):
    m = re.search(r'direction["\']?\s*[:=]\s*["\']?\s*(up|down|left|right)', text, re.I)
    direction = m.group(1).lower() if m else None
    if direction is None:
        low = text.lower()
        for d in ("up", "down", "left", "right"):
            if d in low:
                direction = d
                break
    return {
        "up": "scroll_up",
        "down": "scroll_down",
        "left": "scroll_left",
        "right": "scroll_right",
    }.get(direction, "scroll_down")


def _resolve_system_button(text):
    m = re.search(
        r'(?:button|key|keyevent)["\']?\s*[:=]\s*["\']?\s*'
        r'(back|home|enter|recent|appselect|menu|overview)',
        text,
        re.I,
    )
    if not m:
        return None
    return {
        "back": "navigate_back",
        "home": "navigate_home",
        "enter": "press_enter",
        "recent": "recent_apps",
        "appselect": "recent_apps",
        "menu": "recent_apps",
        "overview": "recent_apps",
    }.get(m.group(1).lower())


def _explicit_action_name(scope, full_text):
    m = re.search(r'["\']?action["\']?\s*[:=]\s*["\']([a-zA-Z_ \-]+)["\']', scope)
    if not m:
        return None
    raw = _norm_name(m.group(1))
    if raw in ("scroll", "swipe", "scroll_direction"):
        return _resolve_scroll(scope + " " + full_text)
    if raw in ("system_button", "key", "keyevent", "press_key"):
        return _resolve_system_button(scope + " " + full_text)
    return _NAME_ALIASES.get(raw, raw)


def _infer_action_name(text):
    t = text.lower()
    if "long press" in t or "long-press" in t or "long_press" in t:
        return "long_press"
    if "scroll" in t or "swipe" in t:
        return _resolve_scroll(t)
    if any(w in t for w in ("recent apps", "recent app", "app switch", "overview")):
        return "recent_apps"
    if "open app" in t or "open the app" in t or "launch" in t:
        return "open_app"
    if "press enter" in t or "hit enter" in t or "keyboard enter" in t:
        return "press_enter"
    if any(w in t for w in ("type ", "input ", "enter text", "enter the text", "type the")):
        return "type"
    if "select" in t or "choose from" in t or "dropdown" in t:
        return "select"
    if "wait" in t:
        return "wait"
    if "go back" in t or "navigate back" in t or "press back" in t or "tap back" in t:
        return "navigate_back"
    if "go home" in t or "navigate home" in t or "press home" in t or "home screen" in t:
        return "navigate_home"
    if any(w in t for w in ("impossible", "cannot", "can't", "unable", "infeasible", "incomplete")):
        return "task_impossible"
    if any(w in t for w in ("task complete", "task is complete", "completed", "finished", "all done", "task done")):
        return "task_complete"
    if any(w in t for w in ("click", "tap", "press", "select", "choose", "touch")):
        return "click"
    return None


def _find_action_type_int(s):
    m = re.search(r'action_type["\']?\s*[:=]\s*["\']?\s*(\d+)', s)
    return int(m.group(1)) if m else None


def _find_click_point(s):
    m = re.search(
        r'(?:click_point|coordinate|point|position)["\']?\s*[:=]\s*[\[\(]\s*(\d+)\s*,\s*(\d+)',
        s,
    )
    if not m:
        m = re.search(r'[\[\(]\s*(\d+)\s*,\s*(\d+)\s*[\]\)]', s)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


def _find_text_field(s, key):
    m = re.search(key + r'["\']?\s*[:=]\s*"([^"]*)"', s)
    if m:
        return m.group(1)
    m = re.search(key + r"['\"]?\s*[:=]\s*'([^']*)'", s)
    if m:
        return m.group(1)
    return None


def _find_any_text(s):
    for key in ("text", "typed_text", "value", "content", "app_name", "input"):
        v = _find_text_field(s, key)
        if v is not None:
            return v
    return None


def _first_quoted(s):
    m = re.search(r'"([^"]{2,})"', s)
    if m:
        return m.group(1)
    m = re.search(r"'([^']{2,})'", s)
    if m:
        return m.group(1)
    return None


def _valid_types(dataset):
    types = set(_NAME_TO_TYPE.get(dataset, {}).values())
    types.update(_REQUIRED_KEYS.get(dataset, {}).keys())
    return types


def _resolve_action_type(scope, text, dataset):
    name_map = _NAME_TO_TYPE.get(dataset, {})

    name = _explicit_action_name(scope, text)
    if name is not None and name in name_map:
        return name_map[name]

    it = _find_action_type_int(scope)
    if it is not None and it in _valid_types(dataset):
        return it

    iname = _infer_action_name(text)
    if iname is not None and iname in name_map:
        return name_map[iname]

    if it is not None:
        return it
    return None


def _build(action_type, dataset, coords, texts):
    required = _REQUIRED_KEYS.get(dataset, {}).get(action_type, [])
    parts = ['"action_type": {}'.format(action_type)]
    for key in required:
        if key == "click_point" and coords is not None:
            parts.append('"click_point": ({},{})'.format(coords[0], coords[1]))
        elif key == "typed_text" and texts.get("typed_text") is not None:
            parts.append('"typed_text": "{}"'.format(texts["typed_text"]))
        elif key == "value" and texts.get("value") is not None:
            parts.append('"value": "{}"'.format(texts["value"]))
        elif key == "app_name" and texts.get("app_name") is not None:
            parts.append('"app_name": "{}"'.format(texts["app_name"]))
    return "{" + ", ".join(parts) + "}"


def extract_action(raw, dataset):
    if not isinstance(raw, str):
        return raw
    dataset = dataset.lower()
    text = _strip_junk(raw).strip()

    scope = _find_scope(text)
    search_space = scope if scope is not None else text

    action_type = _resolve_action_type(search_space, text, dataset)
    if action_type is None:
        return raw

    coords = _find_click_point(search_space)

    generic = _find_any_text(search_space)
    texts = {
        "typed_text": _find_text_field(search_space, "typed_text") or generic,
        "value": _find_text_field(search_space, "value") or generic,
        "app_name": _find_text_field(search_space, "app_name") or generic,
    }
    required = _REQUIRED_KEYS.get(dataset, {}).get(action_type, [])
    if "typed_text" in required and texts["typed_text"] is None:
        texts["typed_text"] = _first_quoted(text)
    if "value" in required and texts["value"] is None:
        texts["value"] = _first_quoted(text)
    if "app_name" in required and texts["app_name"] is None:
        texts["app_name"] = _first_quoted(text)

    return _build(action_type, dataset, coords, texts)
