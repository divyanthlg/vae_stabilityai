"""
Step 4: Deploy
===============
Loads the trained model and runs inference on live camera frames.

Two modes:
    1. Standalone — reads from a webcam / video file (for testing)
    2. ROS — subscribes to an image topic and publishes cmd_vel (uncomment)

Usage:
    python scripts/deploy.py
    python scripts/deploy.py --checkpoint checkpoints/best.pt --source /dev/video0
"""

import argparse
import os
import sys
import time
import yaml
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import OrchardNavModel


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


class Navigator:
    """Wraps the model for real-time inference."""

    def __init__(self, config: dict, checkpoint: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_linear_vel = config["deploy"]["max_linear_vel"]
        self.max_angular_vel = config["deploy"]["max_angular_vel"]
        image_size = config["vae"]["image_size"]

        # Preprocessing (must match training)
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

        # Load model
        print("Loading model...")
        self.model = OrchardNavModel(
            vae_model_id=config["vae"]["model_id"],
            latent_dim=config["compression"]["latent_dim"],
            action_dim=config["policy"]["action_dim"],
            extra_dim=config["policy"]["extra_dim"],
            hidden_dim=config["policy"]["hidden_dim"],
        ).to(self.device)
        self.model.load_trainable(checkpoint)
        self.model.eval()
        print("Model ready.\n")

    @torch.no_grad()
    def predict(self, pil_image: Image.Image) -> dict:
        """
        Args:
            pil_image: RGB PIL Image from camera
        Returns:
            dict with linear_vel (m/s) and angular_vel (rad/s)
        """
        tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        action = self.model(tensor).squeeze(0).cpu().numpy()

        return {
            "linear_vel": float(action[0] * self.max_linear_vel),
            "angular_vel": float(action[1] * self.max_angular_vel),
        }


def run_standalone(nav: Navigator, source: str):
    """Test with webcam or video file using OpenCV."""
    try:
        import cv2
    except ImportError:
        print("OpenCV not found. Install with: pip install opencv-python")
        return

    cap = cv2.VideoCapture(source if not source.isdigit() else int(source))
    if not cap.isOpened():
        print(f"Cannot open video source: {source}")
        return

    print(f"Reading from: {source}")
    print("Press 'q' to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # BGR → RGB → PIL
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)

        # Predict
        t0 = time.time()
        cmd = nav.predict(pil_image)
        dt = time.time() - t0

        # Display
        text = (f"lin: {cmd['linear_vel']:+.3f} m/s | "
                f"ang: {cmd['angular_vel']:+.3f} rad/s | "
                f"{1/dt:.0f} FPS")
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)
        cv2.imshow("Orchard Nav", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ── ROS Integration (uncomment and adapt) ──────────────────────────────────
#
# import rospy
# from sensor_msgs.msg import Image as RosImage
# from geometry_msgs.msg import Twist
# from cv_bridge import CvBridge
#
# class RosNavigator:
#     def __init__(self, nav: Navigator):
#         self.nav = nav
#         self.bridge = CvBridge()
#
#         rospy.init_node("orchard_nav")
#         self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
#         rospy.Subscriber("/camera/color/image_raw", RosImage, self.image_cb)
#         rospy.loginfo("Orchard navigation node started")
#         rospy.spin()
#
#     def image_cb(self, msg: RosImage):
#         cv_image = self.bridge.imgmsg_to_cv2(msg, "rgb8")
#         pil_image = Image.fromarray(cv_image)
#
#         cmd = self.nav.predict(pil_image)
#
#         twist = Twist()
#         twist.linear.x = cmd["linear_vel"]
#         twist.angular.z = cmd["angular_vel"]
#         self.cmd_pub.publish(twist)
#
#         rospy.loginfo_throttle(
#             1.0, f"lin={cmd['linear_vel']:.3f} ang={cmd['angular_vel']:.3f}"
#         )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--source", default="0", help="Camera index or video path")
    parser.add_argument("--ros", action="store_true", help="Run as ROS node")
    args = parser.parse_args()

    config = load_config(args.config)
    ckpt = args.checkpoint or config["deploy"]["checkpoint"]

    nav = Navigator(config, ckpt)

    if args.ros:
        print("ROS mode — uncomment the ROS section in deploy.py first")
        # RosNavigator(nav)
    else:
        run_standalone(nav, args.source)
