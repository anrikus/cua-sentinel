import asyncio
import base64
import io
import logging
import platform

import pyautogui


class LocalComputer:
    """Use pyautogui to take screenshots and perform actions on the local computer."""

    def __init__(self):
        self.size = pyautogui.size()
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.DEBUG)

    @property
    def environment(self):
        system = platform.system()
        if system == "Windows":
            return "windows"
        elif system == "Darwin":
            return "mac"
        elif system == "Linux":
            return "linux"
        else:
            raise NotImplementedError(f"Unsupported operating system: '{system}'")

    @property
    def dimensions(self):
        self.logger.info(f"Local computer screen dimensions: {self.size}")
        return self.size

    @property
    def coordinate_dimensions(self):
        """Get the coordinate space dimensions that pyautogui uses for mouse clicks"""
        return pyautogui.size()

    async def screenshot(self) -> str:
        screenshot = pyautogui.screenshot()
        buffer = io.BytesIO()
        screenshot.save(buffer, format="PNG")
        buffer.seek(0)
        data = bytearray(buffer.getvalue())
        return base64.b64encode(data).decode("utf-8")

    async def click(self, x: int, y: int, button: str = "left") -> None:
        width, height = self.size
        if 0 <= x < width and 0 <= y < height:
            self.logger.info(f"Clicking at ({x}, {y}) with button '{button}'")
            button = "middle" if button == "wheel" else button
            pyautogui.moveTo(x, y, duration=0.1)
            pyautogui.click(x, y, button=button)
            self.logger.info(f"Clicked at ({x}, {y}) with button '{button}'")

    async def double_click(self, x: int, y: int) -> None:
        width, height = self.size
        if 0 <= x < width and 0 <= y < height:
            self.logger.info(f"Double clicking at ({x}, {y})")
            pyautogui.moveTo(x, y, duration=0.1)
            pyautogui.doubleClick(x, y)
            self.logger.info(f"Double clicked at ({x}, {y})")

    async def scroll(self, x: int, y: int, scroll_x: int, scroll_y: int) -> None:
        self.logger.info(f"Scrolling at ({x}, {y}) with delta ({scroll_x}, {scroll_y})")
        pyautogui.moveTo(x, y, duration=0.5)
        pyautogui.scroll(-scroll_y)
        pyautogui.hscroll(scroll_x)
        self.logger.info(f"Scrolled at ({x}, {y}) with delta ({scroll_x}, {scroll_y})")

    async def type(self, text: str) -> None:
        self.logger.info(f"Typing text: {text}")
        pyautogui.write(text)
        self.logger.info(f"Typed text: {text}")

    async def wait(self, ms: int = 1000) -> None:
        self.logger.info(f"Waiting for {ms} ms")
        await asyncio.sleep(ms / 1000)
        self.logger.info(f"Waited for {ms} ms")

    async def move(self, x: int, y: int) -> None:
        self.logger.info(f"Moving mouse to ({x}, {y})")
        pyautogui.moveTo(x, y, duration=0.1)
        self.logger.info(f"Moved mouse to ({x}, {y})")

    async def keypress(self, keys: list[str]) -> None:
        self.logger.info(f"Pressing keys: {keys}")
        keys = [key.lower() for key in keys]
        keymap = {
            "arrowdown": "down",
            "arrowleft": "left",
            "arrowright": "right",
            "arrowup": "up",
        }
        keys = [keymap.get(key, key) for key in keys]
        for key in keys:
            pyautogui.keyDown(key)
        for key in keys:
            pyautogui.keyUp(key)
        self.logger.debug(f"Pressed keys: {keys}")

    async def drag(self, path: list[tuple[int, int]]) -> None:
        self.logger.info(f"Dragging along path: {path}")
        if len(path) <= 1:
            pass
        elif len(path) == 2:
            pyautogui.moveTo(*path[0], duration=0.5)
            pyautogui.dragTo(*path[1], duration=1.0, button="left")
        else:
            pyautogui.moveTo(*path[0], duration=0.5)
            pyautogui.mouseDown(button="left")
            for point in path[1:]:
                pyautogui.dragTo(*point, duration=1.0, mouseDownUp=False)
            pyautogui.mouseUp(button="left")
        self.logger.debug(f"Dragged along path: {path}")
