"""Basir's robot client: runs on the robot's Raspberry Pi 5 and streams it to the laptop's Basir server (docs/59).

It sends the robot's camera (the Hollyland Lyra, USB) with the robot's pose and gravity over the same
`/ws/stream/{device}` wire format the phone page uses (`basir.api.protocol`), and serves the raw camera and its own
status on the Pi's localhost for the robot screen's Camera tab. It depends on numpy, OpenCV and websockets only, so
the Pi never installs the server's AI stack.
"""

__version__ = "0.1.0"
