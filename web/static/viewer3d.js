(() => {
  const MESH_VS = `#version 300 es
    in vec3 aPos;
    in vec3 aNorm;
    uniform mat4 uVP;
    uniform mat4 uModel;
    out vec3 vNorm;
    out vec3 vWorldPos;
    void main() {
      vec4 wp = uModel * vec4(aPos, 1.0);
      vWorldPos = wp.xyz;
      vNorm = normalize(mat3(uModel) * aNorm);
      gl_Position = uVP * wp;
    }`;

  const MESH_FS = `#version 300 es
    precision highp float;
    in vec3 vNorm;
    in vec3 vWorldPos;
    uniform vec4 uColor;
    uniform vec3 uCamPos;
    uniform float uShininess;
    uniform float uFresnel;
    out vec4 fragColor;
    void main() {
      vec3 N = normalize(vNorm);
      if (!gl_FrontFacing) N = -N;
      vec3 V = normalize(uCamPos - vWorldPos);
      vec3 L1 = normalize(vec3(0.55, 0.45, 0.85));
      vec3 L2 = normalize(vec3(-0.6, -0.5, 0.4));
      float d1 = max(dot(N, L1), 0.0);
      float d2 = max(dot(N, L2), 0.0) * 0.45;
      float hemi = 0.28 + 0.22 * clamp(N.z, -1.0, 1.0);
      vec3 H1 = normalize(L1 + V);
      float spec = pow(max(dot(N, H1), 0.0), uShininess) * 0.35;
      vec3 rgb = uColor.rgb * (hemi + d1 * 0.72 + d2) + vec3(spec);
      float a = uColor.a;
      if (uFresnel > 0.0) {
        float rim = pow(1.0 - max(dot(N, V), 0.0), 2.2);
        rgb += uColor.rgb * rim * 0.9;
        a = clamp(a + rim * uFresnel, 0.0, 0.42);
      }
      fragColor = vec4(rgb, a);
    }`;

  const LINE_VS = `#version 300 es
    in vec3 aPos;
    in vec4 aCol;
    uniform mat4 uVP;
    out vec4 vCol;
    void main() {
      vCol = aCol;
      gl_Position = uVP * vec4(aPos, 1.0);
    }`;

  const LINE_FS = `#version 300 es
    precision highp float;
    in vec4 vCol;
    out vec4 fragColor;
    void main() { fragColor = vCol; }`;

  function compile(gl, type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }

  function makeProgram(gl, vs, fs) {
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }

  const I4 = () => new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

  function mat4Mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
      }
    }
    return o;
  }

  function mat4FromPosQuat(pos, quat) {
    const [w, x, y, z] = quat;
    const xx = x * x, yy = y * y, zz = z * z, xy = x * y, xz = x * z, yz = y * z, wx = w * x, wy = w * y, wz = w * z;
    return new Float32Array([
      1 - 2 * (yy + zz), 2 * (xy + wz), 2 * (xz - wy), 0,
      2 * (xy - wz), 1 - 2 * (xx + zz), 2 * (yz + wx), 0,
      2 * (xz + wy), 2 * (yz - wx), 1 - 2 * (xx + yy), 0,
      pos[0], pos[1], pos[2], 1,
    ]);
  }

  function mat4FromPosScale(pos, s) {
    return new Float32Array([s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, pos[0], pos[1], pos[2], 1]);
  }

  function mat4Perspective(fovRad, aspect, near, far) {
    const f = 1 / Math.tan(fovRad / 2), nf = 1 / (near - far);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
  }

  function norm3(v) { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; }
  function cross3(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function dot3(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

  function mat4LookAt(eye, target, up = [0, 0, 1]) {
    const z = norm3([eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]]);
    const x = norm3(cross3(up, z));
    const y = cross3(z, x);
    return new Float32Array([
      x[0], y[0], z[0], 0,
      x[1], y[1], z[1], 0,
      x[2], y[2], z[2], 0,
      -dot3(x, eye), -dot3(y, eye), -dot3(z, eye), 1,
    ]);
  }

  function projectPoint(vp, p, w, h) {
    const cx = vp[0] * p[0] + vp[4] * p[1] + vp[8] * p[2] + vp[12];
    const cy = vp[1] * p[0] + vp[5] * p[1] + vp[9] * p[2] + vp[13];
    const cw = vp[3] * p[0] + vp[7] * p[1] + vp[11] * p[2] + vp[15];
    if (cw <= 0.01) return null;
    return [(cx / cw * 0.5 + 0.5) * w, (1 - (cy / cw * 0.5 + 0.5)) * h];
  }

  function parseBinarySTL(buf) {
    const dv = new DataView(buf);
    const count = dv.getUint32(80, true);
    const out = new Float32Array(count * 18);
    let o = 84, j = 0;
    for (let i = 0; i < count; i++) {
      let nx = dv.getFloat32(o, true), ny = dv.getFloat32(o + 4, true), nz = dv.getFloat32(o + 8, true);
      const ax = dv.getFloat32(o + 12, true), ay = dv.getFloat32(o + 16, true), az = dv.getFloat32(o + 20, true);
      const bx = dv.getFloat32(o + 24, true), by = dv.getFloat32(o + 28, true), bz = dv.getFloat32(o + 32, true);
      const cx = dv.getFloat32(o + 36, true), cy = dv.getFloat32(o + 40, true), cz = dv.getFloat32(o + 44, true);
      if (Math.hypot(nx, ny, nz) < 1e-5) {
        const cr = cross3([bx - ax, by - ay, bz - az], [cx - ax, cy - ay, cz - az]);
        [nx, ny, nz] = norm3(cr);
      }
      out[j++] = ax; out[j++] = ay; out[j++] = az; out[j++] = nx; out[j++] = ny; out[j++] = nz;
      out[j++] = bx; out[j++] = by; out[j++] = bz; out[j++] = nx; out[j++] = ny; out[j++] = nz;
      out[j++] = cx; out[j++] = cy; out[j++] = cz; out[j++] = nx; out[j++] = ny; out[j++] = nz;
      o += 50;
    }
    return { data: out, count: count * 3 };
  }

  function buildPositionsToPN(positions) {
    const triCount = positions.length / 9;
    const out = new Float32Array(triCount * 18);
    let j = 0;
    for (let i = 0; i < triCount; i++) {
      const k = i * 9;
      const ax = positions[k], ay = positions[k + 1], az = positions[k + 2];
      const bx = positions[k + 3], by = positions[k + 4], bz = positions[k + 5];
      const cx = positions[k + 6], cy = positions[k + 7], cz = positions[k + 8];
      const [nx, ny, nz] = norm3(cross3([bx - ax, by - ay, bz - az], [cx - ax, cy - ay, cz - az]));
      out[j++] = ax; out[j++] = ay; out[j++] = az; out[j++] = nx; out[j++] = ny; out[j++] = nz;
      out[j++] = bx; out[j++] = by; out[j++] = bz; out[j++] = nx; out[j++] = ny; out[j++] = nz;
      out[j++] = cx; out[j++] = cy; out[j++] = cz; out[j++] = nx; out[j++] = ny; out[j++] = nz;
    }
    return { data: out, count: triCount * 3 };
  }

  function buildSphere(lat = 10, lon = 14) {
    const verts = [];
    for (let i = 0; i < lat; i++) {
      const t0 = Math.PI * i / lat, t1 = Math.PI * (i + 1) / lat;
      for (let j = 0; j < lon; j++) {
        const p0 = 2 * Math.PI * j / lon, p1 = 2 * Math.PI * (j + 1) / lon;
        const pt = (t, p) => [Math.sin(t) * Math.cos(p), Math.sin(t) * Math.sin(p), Math.cos(t)];
        const a = pt(t0, p0), b = pt(t1, p0), c = pt(t1, p1), d = pt(t0, p1);
        [a, b, c, a, c, d].forEach((v) => verts.push(v[0], v[1], v[2], v[0], v[1], v[2]));
      }
    }
    return { data: new Float32Array(verts), count: verts.length / 6 };
  }

  class SO101Viewer3D {
    constructor(glCanvas, hudCanvas, loadingEl) {
      this.canvas = glCanvas;
      this.hud = hudCanvas;
      this.hudCtx = hudCanvas.getContext("2d");
      this.loadingEl = loadingEl;
      this.gl = glCanvas.getContext("webgl2", { antialias: true, alpha: false });
      this.meshCache = new Map();
      this.geoms = [];
      this.bodyLabels = {};
      this.state = null;
      this.showDome = false;
      this.showLabels = false;
      this.showAxes = true;
      this.yaw = -0.68;
      this.pitch = 0.42;
      this.dist = 0.88;
      this.target = [0.16, 0.0, 0.14];

      if (!this.gl) {
        if (loadingEl) loadingEl.textContent = "WebGL2 unavailable in this browser.";
        return;
      }
      const gl = this.gl;
      this.meshProg = makeProgram(gl, MESH_VS, MESH_FS);
      this.lineProg = makeProgram(gl, LINE_VS, LINE_FS);
      this.meshLoc = {
        pos: gl.getAttribLocation(this.meshProg, "aPos"),
        norm: gl.getAttribLocation(this.meshProg, "aNorm"),
        vp: gl.getUniformLocation(this.meshProg, "uVP"),
        model: gl.getUniformLocation(this.meshProg, "uModel"),
        color: gl.getUniformLocation(this.meshProg, "uColor"),
        cam: gl.getUniformLocation(this.meshProg, "uCamPos"),
        shin: gl.getUniformLocation(this.meshProg, "uShininess"),
        fres: gl.getUniformLocation(this.meshProg, "uFresnel"),
      };
      this.lineLoc = {
        pos: gl.getAttribLocation(this.lineProg, "aPos"),
        col: gl.getAttribLocation(this.lineProg, "aCol"),
        vp: gl.getUniformLocation(this.lineProg, "uVP"),
      };
      this.sphereGpu = this._uploadMesh(buildSphere());
      this.domeSurfGpu = null;
      this.domeWireGpu = null;
      this.dynLineVao = gl.createVertexArray();
      this.dynLineBuf = gl.createBuffer();
      gl.bindVertexArray(this.dynLineVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.dynLineBuf);
      gl.enableVertexAttribArray(this.lineLoc.pos);
      gl.vertexAttribPointer(this.lineLoc.pos, 3, gl.FLOAT, false, 28, 0);
      gl.enableVertexAttribArray(this.lineLoc.col);
      gl.vertexAttribPointer(this.lineLoc.col, 4, gl.FLOAT, false, 28, 12);
      gl.bindVertexArray(null);
      this._renderErrorLogged = false;
      this._bindCamera();
      this._resize();
      window.addEventListener("resize", () => this._resize());
      if (typeof ResizeObserver !== "undefined" && glCanvas.parentElement) {
        this._resizeObserver = new ResizeObserver(() => this._resize());
        this._resizeObserver.observe(glCanvas.parentElement);
      }
      this._loop();
    }

    _uploadMesh(parsed) {
      const gl = this.gl;
      const vao = gl.createVertexArray();
      const vbo = gl.createBuffer();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, parsed.data, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(this.meshLoc.pos);
      gl.vertexAttribPointer(this.meshLoc.pos, 3, gl.FLOAT, false, 24, 0);
      gl.enableVertexAttribArray(this.meshLoc.norm);
      gl.vertexAttribPointer(this.meshLoc.norm, 3, gl.FLOAT, false, 24, 12);
      gl.bindVertexArray(null);
      return { vao, vbo, count: parsed.count };
    }

    async loadScene(scene) {
      if (!this.gl || !scene) return;
      this.geoms = (scene.geoms || []).map((g) => ({
        ...g,
        localMat: mat4FromPosQuat(g.pos, g.quat),
      }));
      this.bodyLabels = scene.body_labels || {};
      this.updateDome(scene.dome);

      const files = [...new Set(this.geoms.map((g) => g.file))].filter((f) => !this.meshCache.has(f));
      if (files.length && this.loadingEl) {
        this.loadingEl.textContent = `Loading 3D LeRobot CAD meshes (${files.length})…`;
        this.loadingEl.classList.remove("hidden");
      }
      await Promise.all(files.map(async (f) => {
        const res = await fetch(`/api/model/stl/${encodeURIComponent(f)}`);
        if (!res.ok) throw new Error(`Failed loading ${f}`);
        this.meshCache.set(f, this._uploadMesh(parseBinarySTL(await res.arrayBuffer())));
      }));
      if (this.loadingEl) this.loadingEl.classList.add("hidden");
    }

    updateDome(dome) {
      if (!this.gl || !dome) return;
      const gl = this.gl;
      if (this.domeSurfGpu) {
        if (this.domeSurfGpu.vbo) gl.deleteBuffer(this.domeSurfGpu.vbo);
        if (this.domeSurfGpu.vao) gl.deleteVertexArray(this.domeSurfGpu.vao);
        this.domeSurfGpu = null;
      }
      if (this.domeWireGpu) {
        if (this.domeWireGpu.vbo) gl.deleteBuffer(this.domeWireGpu.vbo);
        if (this.domeWireGpu.vao) gl.deleteVertexArray(this.domeWireGpu.vao);
        this.domeWireGpu = null;
      }
      if (dome.surface_positions?.length) {
        this.domeSurfGpu = this._uploadMesh(buildPositionsToPN(dome.surface_positions));
      }
      const wl = dome.wire_lines || [];
      if (wl.length) {
        const arr = new Float32Array((wl.length / 3) * 7);
        for (let i = 0, j = 0; i < wl.length; i += 3) {
          arr[j++] = wl[i]; arr[j++] = wl[i + 1]; arr[j++] = wl[i + 2];
          arr[j++] = 0.22; arr[j++] = 0.72; arr[j++] = 0.98; arr[j++] = 0.42;
        }
        const vao = gl.createVertexArray();
        const vbo = gl.createBuffer();
        gl.bindVertexArray(vao);
        gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
        gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(this.lineLoc.pos);
        gl.vertexAttribPointer(this.lineLoc.pos, 3, gl.FLOAT, false, 28, 0);
        gl.enableVertexAttribArray(this.lineLoc.col);
        gl.vertexAttribPointer(this.lineLoc.col, 4, gl.FLOAT, false, 28, 12);
        gl.bindVertexArray(null);
        this.domeWireGpu = { vao, vbo, count: wl.length / 3 };
      }
    }

    updateState(state) { this.state = state; }

    setView(preset) {
      if (preset === "iso") { this.yaw = -0.68; this.pitch = 0.42; this.dist = 0.88; this.target = [0.16, 0, 0.14]; }
      else if (preset === "side") { this.yaw = -Math.PI / 2; this.pitch = 0.06; this.dist = 0.88; this.target = [0.18, 0, 0.16]; }
      else if (preset === "top") { this.yaw = -Math.PI / 2; this.pitch = 1.48; this.dist = 0.96; this.target = [0.14, 0, 0.05]; }
      else if (preset === "front") { this.yaw = 0.0; this.pitch = 0.18; this.dist = 0.86; this.target = [0.08, 0, 0.16]; }
      else if (preset === "gripper" && this.state?.ee_pose?.pos) {
        this.target = [...this.state.ee_pose.pos];
        this.yaw = -0.6; this.pitch = 0.35; this.dist = 0.24;
      }
    }

    _resize() {
      const rect = this.canvas.parentElement.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(300, Math.floor(rect.width)), h = Math.max(260, Math.floor(rect.height));
      this.canvas.width = Math.floor(w * dpr); this.canvas.height = Math.floor(h * dpr);
      this.hud.width = Math.floor(w * dpr); this.hud.height = Math.floor(h * dpr);
      this.hud.style.width = `${w}px`; this.hud.style.height = `${h}px`;
      this.dpr = dpr;
    }

    _bindCamera() {
      let dragging = false, panning = false, lx = 0, ly = 0;
      this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
      this.canvas.addEventListener("pointerdown", (e) => {
        dragging = true; panning = e.button === 2 || e.shiftKey; lx = e.clientX; ly = e.clientY;
        this.canvas.setPointerCapture(e.pointerId);
      });
      this.canvas.addEventListener("pointermove", (e) => {
        if (!dragging) return;
        const dx = e.clientX - lx, dy = e.clientY - ly; lx = e.clientX; ly = e.clientY;
        if (panning) {
          const right = [Math.sin(this.yaw), -Math.cos(this.yaw), 0];
          const s = this.dist * 0.0018;
          this.target[0] += right[0] * dx * s; this.target[1] += right[1] * dx * s; this.target[2] += dy * s;
        } else {
          this.yaw -= dx * 0.008;
          this.pitch = Math.max(-0.08, Math.min(1.52, this.pitch + dy * 0.008));
        }
      });
      this.canvas.addEventListener("pointerup", () => { dragging = false; });
      this.canvas.addEventListener("wheel", (e) => {
        e.preventDefault();
        this.dist = Math.max(0.14, Math.min(1.8, this.dist * (1 + e.deltaY * 0.001)));
      }, { passive: false });
    }

    _drawLines(dataArr, count, vp) {
      if (!count) return;
      const gl = this.gl;
      gl.useProgram(this.lineProg);
      gl.uniformMatrix4fv(this.lineLoc.vp, false, vp);
      gl.bindVertexArray(this.dynLineVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.dynLineBuf);
      gl.bufferData(gl.ARRAY_BUFFER, dataArr, gl.DYNAMIC_DRAW);
      gl.drawArrays(gl.LINES, 0, count);
      gl.bindVertexArray(null);
    }

    _render() {
      const gl = this.gl;
      const w = this.canvas.width, h = this.canvas.height;
      gl.viewport(0, 0, w, h);
      gl.clearColor(0.012, 0.027, 0.071, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

      const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
      const eye = [
        this.target[0] + this.dist * cp * Math.cos(this.yaw),
        this.target[1] + this.dist * cp * Math.sin(this.yaw),
        this.target[2] + this.dist * sp,
      ];
      const vp = mat4Mul(mat4Perspective(0.76, w / h, 0.01, 10.0), mat4LookAt(eye, this.target));
      const st = this.state;
      const floorZ = st?.floor_z_m || 0.0;

      // Dynamic lines: floor grid, base axes, taught point clearance shafts, sequence path, TCP axes.
      const lines = [];
      const pushSeg = (a, b, c) => lines.push(a[0], a[1], a[2], ...c, b[0], b[1], b[2], ...c);
      for (let g = -0.5; g <= 0.501; g += 0.1) {
        const col = Math.abs(g) < 0.001 ? [0.0, 0.651, 0.957, 0.45] : [0.14, 0.17, 0.23, 0.55];
        pushSeg([-0.5, g, floorZ], [0.5, g, floorZ], col);
        pushSeg([g, -0.5, floorZ], [g, 0.5, floorZ], col);
      }
      pushSeg([0, 0, floorZ + 0.001], [0.12, 0, floorZ + 0.001], [0.95, 0.28, 0.28, 0.9]);
      pushSeg([0, 0, floorZ + 0.001], [0, 0.12, floorZ + 0.001], [0.22, 0.85, 0.42, 0.9]);
      pushSeg([0, 0, floorZ + 0.001], [0, 0, floorZ + 0.12], [0.30, 0.62, 1.0, 0.9]);

      const pts = st?.program?.points || [];
      const above = st?.above_points || {};
      pts.forEach((pt, i) => {
        const col = pt.kind === "pick" ? [0.0, 0.651, 0.957, 0.95] : pt.kind === "drop" ? [0.965, 0.2, 0.604, 0.95] : [0.882, 0.165, 0.984, 0.95];
        if (above[pt.id]) pushSeg(pt.xyz_m, above[pt.id], col);
        if (i > 0) pushSeg(pts[i - 1].xyz_m, pt.xyz_m, [0.45, 0.55, 0.70, 0.45]);
      });

      if (this.showAxes && st?.ee_pose) {
        const p = st.ee_pose.pos, m = st.ee_pose.xmat, L = 0.048;
        pushSeg(p, [p[0] + m[0] * L, p[1] + m[3] * L, p[2] + m[6] * L], [1, 0.25, 0.25, 1]);
        pushSeg(p, [p[0] + m[1] * L, p[1] + m[4] * L, p[2] + m[7] * L], [0.2, 0.95, 0.4, 1]);
        pushSeg(p, [p[0] + m[2] * L, p[1] + m[5] * L, p[2] + m[8] * L], [0.25, 0.65, 1, 1]);
      }
      this._drawLines(new Float32Array(lines), lines.length / 7, vp);

      // Opaque CAD robot meshes (all 7 bodies including animated moving jaw!).
      gl.useProgram(this.meshProg);
      gl.uniformMatrix4fv(this.meshLoc.vp, false, vp);
      gl.uniform3fv(this.meshLoc.cam, eye);
      gl.uniform1f(this.meshLoc.shin, 42.0);
      gl.uniform1f(this.meshLoc.fres, 0.0);
      const poses = st?.body_poses || {};
      this.geoms.forEach((g) => {
        const gpu = this.meshCache.get(g.file);
        const bp = poses[g.body];
        if (!gpu || !bp) return;
        const model = mat4Mul(mat4FromPosQuat(bp.pos, bp.quat), g.localMat);
        gl.uniformMatrix4fv(this.meshLoc.model, false, model);
        gl.uniform4fv(this.meshLoc.color, g.color);
        gl.bindVertexArray(gpu.vao);
        gl.drawArrays(gl.TRIANGLES, 0, gpu.count);
      });
      gl.bindVertexArray(null);

      // Marker spheres (TCP, Base, Pick/Drop/Waypoint).
      gl.bindVertexArray(this.sphereGpu.vao);
      const drawSphere = (p, r, col) => {
        gl.uniformMatrix4fv(this.meshLoc.model, false, mat4FromPosScale(p, r));
        gl.uniform4fv(this.meshLoc.color, col);
        gl.drawArrays(gl.TRIANGLES, 0, this.sphereGpu.count);
      };
      if (st?.ee_pose) drawSphere(st.ee_pose.pos, 0.006, [0.98, 0.75, 0.14, 1.0]);
      if (st?.base_xyz_m) drawSphere(st.base_xyz_m, 0.009, [0.96, 0.62, 0.04, 1.0]);
      pts.forEach((pt) => {
        const col = pt.kind === "pick" ? [0.0, 0.651, 0.957, 1.0] : pt.kind === "drop" ? [0.965, 0.2, 0.604, 1.0] : [0.882, 0.165, 0.984, 1.0];
        drawSphere(pt.xyz_m, 0.010, col);
      });
      gl.bindVertexArray(null);

      // Translucent 3D Configuration-Space Dome (rendered last with depthMask=false).
      if (this.showDome && this.domeSurfGpu) {
        gl.depthMask(false);
        if (this.domeWireGpu) {
          gl.useProgram(this.lineProg);
          gl.uniformMatrix4fv(this.lineLoc.vp, false, vp);
          gl.bindVertexArray(this.domeWireGpu.vao);
          gl.drawArrays(gl.LINES, 0, this.domeWireGpu.count);
          gl.bindVertexArray(null);
        }
        gl.useProgram(this.meshProg);
        gl.uniformMatrix4fv(this.meshLoc.vp, false, vp);
        gl.uniformMatrix4fv(this.meshLoc.model, false, I4());
        gl.uniform3fv(this.meshLoc.cam, eye);
        gl.uniform1f(this.meshLoc.shin, 24.0);
        gl.uniform1f(this.meshLoc.fres, 0.22);
        gl.uniform4fv(this.meshLoc.color, [0.16, 0.58, 0.95, 0.08]);
        gl.bindVertexArray(this.domeSurfGpu.vao);
        gl.drawArrays(gl.TRIANGLES, 0, this.domeSurfGpu.count);
        gl.bindVertexArray(null);
        gl.depthMask(true);
      }

      this._drawHud(vp, w, h, st);
    }

    _drawHud(vp, w, h, st) {
      const ctx = this.hudCtx;
      ctx.clearRect(0, 0, w, h);
      if (!this.showLabels || !st) return;
      ctx.font = `${Math.round(10 * this.dpr)}px "IBM Plex Mono", ui-monospace, monospace`;
      const pill = (p, text, color) => {
        const s = projectPoint(vp, p, w, h);
        if (!s) return;
        const pad = 4 * this.dpr, tw = ctx.measureText(text).width, th = 14 * this.dpr;
        ctx.fillStyle = "rgba(3, 7, 18, 0.88)";
        ctx.fillRect(s[0] - tw / 2 - pad, s[1] - th - 2, tw + pad * 2, th);
        ctx.strokeStyle = color; ctx.lineWidth = 1;
        ctx.strokeRect(s[0] - tw / 2 - pad, s[1] - th - 2, tw + pad * 2, th);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(text, s[0] - tw / 2, s[1] - 5 * this.dpr);
      };
      const poses = st.body_poses || {};
      Object.entries(poses).forEach(([k, v]) => {
        const label = this.bodyLabels[k] || k;
        const col = k === "moving_jaw_so101_v1" ? "#22d3ee" : k === "gripper" ? "#fb923c" : "#eab308";
        pill(v.pos, label, col);
      });
      (st.program?.points || []).forEach((pt, idx) => {
        const col = pt.kind === "pick" ? "#00a6f4" : pt.kind === "drop" ? "#f6339a" : "#e12afb";
        pill(pt.xyz_m, `${idx + 1}. ${pt.name}`, col);
      });
    }

    _loop() {
      try {
        this._render();
      } catch (err) {
        if (!this._renderErrorLogged) {
          this._renderErrorLogged = true;
          console.error("SO101Viewer3D render error:", err);
        }
      }
      requestAnimationFrame(() => this._loop());
    }
  }

  window.SO101Viewer3D = SO101Viewer3D;
})();
