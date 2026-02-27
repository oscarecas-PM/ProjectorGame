import json
import os


class Element:
    def __init__(self, name, data):
        self.name = name
        self.type = data["type"]
        self.position = tuple(data["position"])
        self.size = tuple(data["size"])
        self.states = data["states"]
        self.transitions = data["transitions"]
        self.state = data["initial_state"]

        region = data.get("interactive_region")
        if region:
            self.interactive_region = tuple(region)  # (x, y, w, h)
        else:
            self.interactive_region = None

    @property
    def interactive(self):
        return self.interactive_region is not None

    def get_state_data(self):
        return self.states.get(self.state, {})

    def try_transition(self, action=None):
        """Attempt a state transition. Returns dict of triggers or None."""
        transition = self.transitions.get(self.state)
        if transition is None:
            return None
        if action is not None and transition.get("action") != action:
            return None
        self.state = transition["next"]
        return transition.get("triggers", {})


class Scene:
    def __init__(self, scene_data):
        self.name = scene_data["name"]
        self.background = scene_data.get("background", "wall")
        self.elements = {}
        for name, edata in scene_data["elements"].items():
            self.elements[name] = Element(name, edata)

    @classmethod
    def load(cls, path):
        with open(path, "r") as f:
            data = json.load(f)
        return cls(data)

    def get_interactive_elements(self):
        return [e for e in self.elements.values() if e.interactive]

    def activate_element(self, element_name):
        """Activate an element by name, propagate triggers. Returns True if state changed."""
        element = self.elements.get(element_name)
        if element is None:
            return False

        triggers = element.try_transition()
        if triggers is None:
            return False

        # Propagate triggers to other elements
        for target_name, action in triggers.items():
            target = self.elements.get(target_name)
            if target:
                target.try_transition(action)

        return True

    def set_element_state(self, element_name, state):
        """Directly set an element's state (used by triggers)."""
        element = self.elements.get(element_name)
        if element and state in element.states:
            element.state = state
