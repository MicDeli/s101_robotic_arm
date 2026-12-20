"""Flask web application entry point for SO-101 Teach & Follow pick-and-place.

Run from ``s101_robotic_arm`` with ``PYTHONPATH="."``::

    python -m web.app --host 127.0.0.1 --port 5000
"""
from __future__ import annotations

import argparse
from typing import Any

from flask import Flask, jsonify, render_template, request, send_file

from web.robot_mesh import resolve_stl_path
from web.robot_service import RobotService


def create_app(service: RobotService | None = None) -> Flask:
    """Create and configure the Flask app bound to ``service``."""
    app = Flask(__name__)
    svc = service or RobotService()
    app.config["ROBOT_SERVICE"] = svc

    def _body() -> dict[str, Any]:
        return request.get_json(silent=True) or {}

    def _handle(fn):
        try:
            return jsonify({"ok": True, **(fn() or {})})
        except KeyError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 404
        except (ValueError, RuntimeError) as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:  # noqa: BLE001
            return jsonify({"ok": False, "error": f"Unexpected error: {exc}"}), 500

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/state")
    def api_state():
        return _handle(lambda: {"state": svc.get_state()})

    @app.post("/api/connect")
    def api_connect():
        data = _body()
        return _handle(lambda: {
            "state": svc.connect(
                mode=str(data.get("mode", "sim")),
                port=str(data.get("port", "COM10")),
                robot_id=str(data.get("robot_id", "miqi_bot")),
                use_compensation=bool(data.get("use_compensation", True)),
            )
        })

    @app.post("/api/disconnect")
    def api_disconnect():
        return _handle(lambda: {"state": svc.disconnect()})

    @app.post("/api/teach-mode")
    def api_teach_mode():
        data = _body()
        return _handle(lambda: {"state": svc.set_teach_mode(bool(data.get("enabled", False)))})

    @app.post("/api/recover")
    def api_recover():
        def run():
            ok, msg = svc.recover()
            return {"recovered": ok, "message": msg, "state": svc.get_state()}
        return _handle(run)

    @app.post("/api/stop")
    def api_stop():
        svc.stop()
        return jsonify({"ok": True, "state": svc.get_state()})

    @app.post("/api/emergency-stop")
    def api_estop():
        svc.emergency_stop()
        return jsonify({"ok": True, "state": svc.get_state()})

    @app.post("/api/move/joints")
    def api_move_joints():
        data = _body()
        return _handle(lambda: (svc.move_joints(data["q_deg"]), {"state": svc.get_state()})[1])

    @app.post("/api/move/cartesian")
    def api_move_cartesian():
        data = _body()
        return _handle(lambda: (svc.move_cartesian(data["xyz_mm"]), {"state": svc.get_state()})[1])

    @app.post("/api/jog")
    def api_jog():
        data = _body()
        return _handle(lambda: (svc.jog_cartesian(data["delta_mm"]), {"state": svc.get_state()})[1])

    @app.post("/api/jog/start")
    def api_jog_start():
        data = _body()
        return _handle(lambda: (svc.start_continuous_jog(data["direction"]), {"state": svc.get_state()})[1])

    @app.post("/api/jog/heartbeat")
    def api_jog_heartbeat():
        svc.heartbeat_jog()
        return jsonify({"ok": True})

    @app.post("/api/jog/stop")
    def api_jog_stop():
        svc.stop_continuous_jog()
        return jsonify({"ok": True, "state": svc.get_state()})

    @app.post("/api/gripper")
    def api_gripper():
        data = _body()
        strength = data.get("strength_pct")
        return _handle(lambda: {
            "state": svc.set_gripper(
                float(data.get("value_pct", 50.0)),
                strength_pct=None if strength is None else float(strength),
            )
        })

    @app.post("/api/manual-pose")
    def api_manual_pose():
        data = _body()
        g = data.get("gripper_pct")
        return _handle(lambda: {
            "state": svc.set_manual_pose(data["q_deg"], gripper_pct=None if g is None else float(g))
        })

    @app.post("/api/base/go")
    def api_base_go():
        return _handle(lambda: (svc.go_to_base(), {"state": svc.get_state()})[1])

    @app.get("/api/program")
    def api_get_program():
        return jsonify({"ok": True, "program": svc.program.to_dict()})

    @app.post("/api/program/settings")
    def api_program_settings():
        return _handle(lambda: {"program": svc.update_program_settings(_body())})

    @app.post("/api/program/points")
    def api_add_point():
        return _handle(lambda: {"point": svc.record_point(_body()).to_dict(), "state": svc.get_state()})

    @app.put("/api/program/points/<point_id>")
    def api_update_point(point_id: str):
        return _handle(lambda: {"point": svc.update_point(point_id, _body()).to_dict(), "state": svc.get_state()})

    @app.delete("/api/program/points/<point_id>")
    def api_delete_point(point_id: str):
        return _handle(lambda: (svc.delete_point(point_id), {"state": svc.get_state()})[1])

    @app.post("/api/program/points/reorder")
    def api_reorder_points():
        data = _body()
        return _handle(lambda: (svc.reorder_points(list(data.get("ordered_ids", []))), {"state": svc.get_state()})[1])

    @app.post("/api/program/points/<point_id>/goto")
    def api_goto_point(point_id: str):
        return _handle(lambda: (svc.go_to_point(point_id), {"state": svc.get_state()})[1])

    @app.post("/api/program/base")
    def api_set_base():
        return _handle(lambda: {"base_q_rad": svc.set_base_here(), "state": svc.get_state()})

    @app.post("/api/program/preview")
    def api_preview_program():
        return _handle(lambda: {"preview": svc.preview_program()})

    @app.post("/api/program/run")
    def api_run_program():
        return _handle(lambda: (svc.run_program(), {"state": svc.get_state()})[1])

    @app.get("/api/programs")
    def api_list_programs():
        return jsonify({"ok": True, "programs": svc.get_programs_list()})

    @app.post("/api/programs/save")
    def api_save_program():
        data = _body()
        return _handle(lambda: {"path": str(svc.save_program(data.get("name"))), "programs": svc.get_programs_list()})

    @app.post("/api/programs/load")
    def api_load_program():
        data = _body()
        return _handle(lambda: {"program": svc.load_program(str(data["name"])), "state": svc.get_state()})

    @app.get("/api/model/scene")
    def api_model_scene():
        fz_arg = request.args.get("floor_z_m")
        return _handle(lambda: {"scene": svc.get_scene_model(None if fz_arg is None else float(fz_arg))})

    @app.get("/api/model/stl/<path:filename>")
    def api_model_stl(filename: str):
        try:
            path = resolve_stl_path(filename)
        except KeyError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 404
        return send_file(path, mimetype="application/octet-stream", max_age=86400)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="SO-101 Teach & Follow Flask Web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    app = create_app()
    print(f"SO-101 Teach & Follow Web UI running at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
