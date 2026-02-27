import time
import config


class InteractionManager:
    def __init__(self):
        # Per-element cooldown tracking: element_name -> last_trigger_time_ms
        self._cooldowns = {}

    def hit_test(self, proj_points, scene, current_time_ms):
        """Test projected points against interactive regions.
        proj_points: list of (px, py) in projector coordinates
        Returns list of element names that were hit (after debounce).
        """
        hits = []
        interactive = scene.get_interactive_elements()

        for px, py in proj_points:
            for element in interactive:
                rx, ry, rw, rh = element.interactive_region
                if rx <= px <= rx + rw and ry <= py <= ry + rh:
                    # Check debounce cooldown
                    last = self._cooldowns.get(element.name, -config.DEBOUNCE_COOLDOWN_MS)
                    if current_time_ms - last >= config.DEBOUNCE_COOLDOWN_MS:
                        if element.name not in hits:
                            hits.append(element.name)
                    break  # One point can only hit one element

        return hits

    def mark_triggered(self, element_name, current_time_ms):
        """Record that an element was triggered for debounce tracking."""
        self._cooldowns[element_name] = current_time_ms

    def hit_test_mouse(self, mouse_pos, scene, scale, offset, current_time_ms):
        """Hit test a mouse click in dev mode.
        mouse_pos: (mx, my) in window coordinates
        scale: scene scale factor
        offset: (ox, oy) scene offset in window
        Returns element name or None.
        """
        mx, my = mouse_pos
        ox, oy = offset

        # Convert mouse pos to projector coordinates
        proj_x = (mx - ox) / scale
        proj_y = (my - oy) / scale

        hits = self.hit_test([(proj_x, proj_y)], scene, current_time_ms)
        return hits[0] if hits else None
