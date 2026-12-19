"""Single-packet Feetech STS3215 GroupSyncRead over contiguous telemetry bytes 56..63."""
from __future__ import annotations

from typing import Any, Sequence


class BulkTelemetryReader:
    """Reads Present_Position/Velocity/Load/Voltage/Temperature in one UART transaction."""

    START_ADDR = 56
    LENGTH = 8

    def __init__(self, bus: Any, servo_names: Sequence[str]) -> None:
        self._bus = bus
        self._names = tuple(servo_names)
        self._motor_ids = [bus.motors[n].id for n in self._names]
        self._reader: Any = None
        self.active = False

    def initialize(self) -> tuple[dict[str, float], dict[str, float], dict[str, float]] | None:
        """Enable bulk reads if the first decoded position packet matches ``sync_read``."""
        self.active = False
        self._reader = None
        try:
            import scservo_sdk as scs

            reader = scs.GroupSyncRead(
                self._bus.port_handler, self._bus.packet_handler, self.START_ADDR, self.LENGTH
            )
            for mid in self._motor_ids:
                reader.addParam(mid)
            pos, _, load, volt, temp = self.read(reader)
            ref_pos = self._bus.sync_read("Present_Position", list(self._names), normalize=True, num_retry=2)
            if max(abs(float(pos[n]) - float(ref_pos[n])) for n in self._names) <= 0.15:
                self._reader = reader
                self.active = True
                return load, volt, temp
        except Exception:  # noqa: BLE001
            self._reader = None
            self.active = False
        return None

    def read(
        self, reader: Any | None = None
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
        """Execute one GroupSyncRead(56..63) and return (pos, vel, load, volt, temp) dicts."""
        rdr = self._reader if reader is None else reader
        comm = -1
        for _ in range(2):
            comm = rdr.txRxPacket()
            if self._bus._is_comm_success(comm):
                break
        if not self._bus._is_comm_success(comm):
            raise ConnectionError(self._bus.packet_handler.getTxRxResult(comm))
        for mid in self._motor_ids:
            if not rdr.isAvailable(mid, self.START_ADDR, self.LENGTH):
                raise ConnectionError(f"Bulk telemetry unavailable for servo id={mid}")

        raw_pos = {mid: int(rdr.getData(mid, 56, 2)) for mid in self._motor_ids}
        raw_vel = {mid: int(rdr.getData(mid, 58, 2)) for mid in self._motor_ids}
        raw_load = {mid: int(rdr.getData(mid, 60, 2)) for mid in self._motor_ids}
        raw_volt = {mid: int(rdr.getData(mid, 62, 1)) for mid in self._motor_ids}
        raw_temp = {mid: int(rdr.getData(mid, 63, 1)) for mid in self._motor_ids}

        dec_pos = self._bus._normalize(self._bus._decode_sign("Present_Position", raw_pos))
        dec_vel = self._bus._decode_sign("Present_Velocity", raw_vel)
        dec_load = self._bus._decode_sign("Present_Load", raw_load)

        pos_out: dict[str, float] = {}
        vel_out: dict[str, float] = {}
        load_out: dict[str, float] = {}
        volt_out: dict[str, float] = {}
        temp_out: dict[str, float] = {}
        for name, mid in zip(self._names, self._motor_ids):
            pos_out[name] = float(dec_pos[mid])
            vel_out[name] = float(dec_vel[mid])
            load_out[name] = float(dec_load[mid])
            volt_out[name] = float(raw_volt[mid])
            temp_out[name] = float(raw_temp[mid])
        return pos_out, vel_out, load_out, volt_out, temp_out
