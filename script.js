import { HandLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

// ---- COLOR PALETTE (choose your sphere color) ----
// Uncomment one of the presets or define your own hue (0-360), saturation (0-100), lightness (0-100)
// This also drives the UI accent color (gauge, brackets, buttons) via CSS variables — see syncThemeVars() below.
const COLOR_PALETTE = {
    // CYAN (original)
    h: 195, s: 100, l: 70,
    // PURPLE:  { h: 280, s: 90, l: 65 },
    // ORANGE:  { h: 30, s: 100, l: 65 },
    // GREEN:   { h: 145, s: 90, l: 60 },
    // PINK:    { h: 340, s: 90, l: 70 },
    // GOLD:    { h: 45, s: 100, l: 60 },
};
const { h: HUE, s: SAT, l: LIGHT } = COLOR_PALETTE;

// Sync the CSS custom properties so the whole UI (gauge, brackets, glows,
// button) re-themes automatically whenever COLOR_PALETTE changes.
function syncThemeVars() {
    const root = document.documentElement.style;
    root.setProperty('--hue', HUE);
    root.setProperty('--sat', SAT + '%');
    root.setProperty('--light', LIGHT + '%');
}
syncThemeVars();

// ---- DOM REFS ----
const video = document.getElementById('video');
const canvas = document.getElementById('fx');
const ctx = canvas.getContext('2d');
const gaugeEl = document.getElementById('gauge');
const gaugeValue = document.getElementById('gauge-value');
const statusPill = document.getElementById('status-pill');
const overlay = document.getElementById('overlay-msg');
const startBtn = document.getElementById('start-btn');
const overlayErr = document.getElementById('overlay-err');

// ---- STATE ----
let handLandmarker = null;
let running = false;
let lastVideoTime = -1;
let animationId = null;

// ---- SPHERE ----
const sphere = {
    x: 0,
    y: 0,
    radius: 0,
    targetX: 0,
    targetY: 0,
    targetRadius: 0,
    charge: 0,
    targetCharge: 0,
    visible: 0,
    targetVisible: false,
    rotation: 0,
    pulse: 0
};

// ---- PARTICLES ----
const PARTICLE_COUNT = 60;
const particles = [];
for (let i = 0; i < PARTICLE_COUNT; i++) {
    particles.push({
        angle: Math.random() * Math.PI * 2,
        speed: 0.008 + Math.random() * 0.025,
        radiusFactor: 0.5 + Math.random() * 0.8,
        tilt: Math.random() * Math.PI,
        size: 1 + Math.random() * 2.5,
        wobble: Math.random() * Math.PI * 2,
        phase: Math.random() * Math.PI * 2
    });
}

// ---- BACKGROUND STARS ----
const STARS = 120;
const stars = [];
for (let i = 0; i < STARS; i++) {
    stars.push({
        x: Math.random(),
        y: Math.random(),
        size: 0.5 + Math.random() * 1.5,
        speed: 0.0003 + Math.random() * 0.0008,
        brightness: 0.3 + Math.random() * 0.7,
        phase: Math.random() * Math.PI * 2
    });
}

// ---- CANVAS RESIZE ----
function resizeCanvas() {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
}
window.addEventListener('resize', resizeCanvas);
resizeCanvas();

// ---- MODEL LOADING ----
async function initModel() {
    const filesetResolver = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );
    handLandmarker = await HandLandmarker.createFromOptions(filesetResolver, {
        baseOptions: {
            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
            delegate: "GPU"
        },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5
    });
}

// ---- CAMERA ----
async function startCamera() {
    const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false
    });
    video.srcObject = stream;
    await new Promise((resolve) => { video.onloadedmetadata = resolve; });
    video.play();
}

// ---- HAND HELPERS ----
function palmCenter(landmarks) {
    const idxs = [0, 5, 9, 13, 17];
    let sx = 0, sy = 0;
    for (const i of idxs) { sx += landmarks[i].x; sy += landmarks[i].y; }
    return { x: sx / idxs.length, y: sy / idxs.length };
}

function handSpan(landmarks) {
    const dx = landmarks[0].x - landmarks[9].x;
    const dy = landmarks[0].y - landmarks[9].y;
    return Math.sqrt(dx * dx + dy * dy);
}

function lerp(a, b, t) { return a + (b - a) * t; }

function clamp(v, min, max) { return Math.max(min, Math.min(max, v)); }

// ---- DRAW HAND SKELETON ----
const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [0, 9], [9, 10], [10, 11], [11, 12],
    [0, 13], [13, 14], [14, 15], [15, 16],
    [0, 17], [17, 18], [18, 19], [19, 20],
    [5, 9], [9, 13], [13, 17]
];

function drawHandSkeleton(landmarks, w, h) {
    if (!landmarks || landmarks.length === 0) return;

    const pts = landmarks.map(l => ({ x: (1 - l.x) * w, y: l.y * h }));

    // ---- Glow lines ----
    ctx.save();
    for (const [i, j] of HAND_CONNECTIONS) {
        const p1 = pts[i];
        const p2 = pts[j];
        if (!p1 || !p2) continue;

        const grad = ctx.createLinearGradient(p1.x, p1.y, p2.x, p2.y);
        grad.addColorStop(0, `hsla(${HUE + 10}, ${SAT}%, ${LIGHT + 10}%, 0.7)`);
        grad.addColorStop(0.5, `hsla(${HUE}, ${SAT}%, ${LIGHT + 20}%, 0.9)`);
        grad.addColorStop(1, `hsla(${HUE + 10}, ${SAT}%, ${LIGHT + 10}%, 0.7)`);

        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.strokeStyle = grad;
        ctx.lineWidth = 2.2;
        ctx.shadowColor = `hsla(${HUE}, 100%, 70%, 0.6)`;
        ctx.shadowBlur = 10;
        ctx.stroke();
    }

    // ---- Joint dots ----
    for (const p of pts) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 4, 0, Math.PI * 2);
        const grad = ctx.createRadialGradient(p.x - 1, p.y - 1, 0, p.x, p.y, 5);
        grad.addColorStop(0, 'rgba(255, 255, 255, 0.95)');
        grad.addColorStop(0.4, `hsla(${HUE}, ${SAT}%, ${LIGHT + 15}%, 0.9)`);
        grad.addColorStop(1, `hsla(${HUE}, ${SAT}%, ${LIGHT}%, 0.3)`);
        ctx.fillStyle = grad;
        ctx.shadowColor = `hsla(${HUE}, 100%, 70%, 0.8)`;
        ctx.shadowBlur = 14;
        ctx.fill();
    }

    // ---- Palm glow ----
    const center = pts[0];
    if (center) {
        const glow = ctx.createRadialGradient(center.x, center.y, 2, center.x, center.y, 50);
        glow.addColorStop(0, `hsla(${HUE}, ${SAT}%, ${LIGHT}%, 0.15)`);
        glow.addColorStop(1, `hsla(${HUE}, ${SAT}%, ${LIGHT}%, 0)`);
        ctx.fillStyle = glow;
        ctx.beginPath();
        ctx.arc(center.x, center.y, 50, 0, Math.PI * 2);
        ctx.fill();
    }

    ctx.restore();
}

// ---- UPDATE TARGETS ----
function updateTargetsFromHands(handsLandmarks) {
    const w = canvas.width, h = canvas.height;

    if (handsLandmarks.length === 0) {
        sphere.targetVisible = false;
        sphere.targetCharge = Math.max(0, sphere.targetCharge - 0.05);
        statusPill.innerHTML = "Show one hand to form the sphere &middot; bring both palms together to <b>charge</b>";
        return;
    }

    const centers = handsLandmarks.map(palmCenter);
    const spans = handsLandmarks.map(handSpan);
    const avgSpan = spans.reduce((a, b) => a + b, 0) / spans.length;
    const baseRadius = avgSpan * w * 0.6;

    if (handsLandmarks.length === 1) {
        const c = centers[0];
        sphere.targetX = (1 - c.x) * w;
        sphere.targetY = c.y * h;
        sphere.targetRadius = Math.max(30, baseRadius * 0.7);
        sphere.targetVisible = true;
        sphere.targetCharge = lerp(sphere.targetCharge, 0.15, 0.15);
        statusPill.innerHTML = "Sphere forming &middot; bring your other hand in to <b>charge it up</b>";
    } else {
        const c1 = centers[0], c2 = centers[1];
        const midX = (c1.x + c2.x) / 2;
        const midY = (c1.y + c2.y) / 2;
        sphere.targetX = (1 - midX) * w;
        sphere.targetY = midY * h;

        const dx = (c1.x - c2.x) * w;
        const dy = (c1.y - c2.y) * h;
        const dist = Math.sqrt(dx * dx + dy * dy);

        const normDist = dist / (baseRadius * 2 + 1);
        const charge = clamp(1 - (normDist - 0.3) / 2.2, 0, 1);

        sphere.targetCharge = charge;
        sphere.targetRadius = Math.max(36, baseRadius * (0.7 + charge * 1.0));
        sphere.targetVisible = true;

        if (charge > 0.75) {
            statusPill.innerHTML = "<b>⚡ Maximum charge!</b> The sphere is roaring";
        } else if (charge > 0.35) {
            statusPill.innerHTML = "Charging&hellip; keep bringing your palms closer";
        } else {
            statusPill.innerHTML = "Two hands detected &middot; move palms closer to <b>charge</b>";
        }
    }
}

// ---- DRAW BACKGROUND ----
let bgTime = 0;

function drawBackground() {
    const w = canvas.width, h = canvas.height;
    bgTime += 0.002;

    // ---- Deep nebula ----
    const grad1 = ctx.createRadialGradient(w * 0.5, h * 0.6, 0, w * 0.5, h * 0.6, Math.max(w, h) * 0.9);
    grad1.addColorStop(0, '#0a2a5a');
    grad1.addColorStop(0.3, '#081840');
    grad1.addColorStop(0.7, '#050e28');
    grad1.addColorStop(1, '#020510');
    ctx.fillStyle = grad1;
    ctx.fillRect(0, 0, w, h);

    // ---- Floating nebula clouds ----
    for (let i = 0; i < 4; i++) {
        const cx = w * (0.2 + 0.6 * (0.5 + 0.5 * Math.sin(bgTime * 0.3 + i * 2.1)));
        const cy = h * (0.3 + 0.5 * (0.5 + 0.5 * Math.sin(bgTime * 0.2 + i * 1.7)));
        const r = Math.max(w, h) * (0.15 + 0.1 * Math.sin(bgTime * 0.15 + i));
        const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
        const alpha = 0.04 + 0.03 * Math.sin(bgTime * 0.2 + i * 1.3);
        grad.addColorStop(0, `hsla(${HUE + 30}, 80%, 50%, ${alpha})`);
        grad.addColorStop(0.5, `hsla(${HUE}, 60%, 30%, ${alpha * 0.6})`);
        grad.addColorStop(1, 'rgba(0,0,0,0)');
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.fill();
    }

    // ---- Stars ----
    for (const star of stars) {
        const sx = star.x * w;
        const sy = star.y * h;
        const twinkle = 0.6 + 0.4 * Math.sin(bgTime * 2 + star.phase);
        const alpha = star.brightness * twinkle * 0.8;
        ctx.beginPath();
        ctx.arc(sx, sy, star.size, 0, Math.PI * 2);
        ctx.fillStyle = `hsla(${HUE + 20}, 50%, 80%, ${alpha})`;
        ctx.shadowColor = `hsla(${HUE}, 80%, 70%, ${alpha * 0.3})`;
        ctx.shadowBlur = 4;
        ctx.fill();
        // drift
        star.x += star.speed * 0.1;
        if (star.x > 1) star.x = 0;
        if (star.x < 0) star.x = 1;
    }
    ctx.shadowBlur = 0;
}

// ---- STEP ----
function step() {
    const posLerp = 0.22;
    sphere.x = lerp(sphere.x || sphere.targetX, sphere.targetX, posLerp);
    sphere.y = lerp(sphere.y || sphere.targetY, sphere.targetY, posLerp);
    sphere.radius = lerp(sphere.radius || 0, sphere.targetRadius, 0.15);
    sphere.charge = lerp(sphere.charge, sphere.targetCharge, 0.08);
    sphere.visible = lerp(sphere.visible ? 1 : 0, sphere.targetVisible ? 1 : 0, 0.15);
    sphere.rotation += 0.015 + sphere.charge * 0.045;
    sphere.pulse += 0.03;

    const chargePct = Math.round(sphere.charge * 100);
    gaugeEl.style.setProperty('--charge', chargePct);
    gaugeValue.textContent = chargePct + '%';
    gaugeEl.setAttribute('aria-label', `Charge level, ${chargePct} percent`);
}

// ---- DRAW SPHERE ----
function drawSphere() {
    if (sphere.visible < 0.02) return;

    const alpha = sphere.visible;
    const r = sphere.radius;
    const cx = sphere.x, cy = sphere.y;
    const charge = sphere.charge;
    const pulse = 1 + 0.03 * Math.sin(sphere.pulse);

    ctx.save();
    ctx.globalAlpha = alpha;

    // ---- Outer glow (layered) ----
    for (let layer = 0; layer < 3; layer++) {
        const scale = 1 + layer * 0.6;
        const glowR = r * (2.0 + charge * 1.2) * scale * pulse;
        const grad = ctx.createRadialGradient(cx, cy, r * 0.1, cx, cy, glowR);
        const opacity = (0.25 + charge * 0.25) / (layer + 1);
        grad.addColorStop(0, `hsla(${HUE}, ${SAT}%, ${LIGHT + 20}%, ${opacity})`);
        grad.addColorStop(0.3, `hsla(${HUE}, ${SAT}%, ${LIGHT - 10}%, ${opacity * 0.7})`);
        grad.addColorStop(0.7, `hsla(${HUE - 20}, ${SAT}%, ${LIGHT - 30}%, ${opacity * 0.3})`);
        grad.addColorStop(1, 'rgba(0,0,0,0)');
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(cx, cy, glowR, 0, Math.PI * 2);
        ctx.fill();
    }

    // ---- Orbiting particles ----
    ctx.save();
    for (const p of particles) {
        p.angle += p.speed * (1 + charge * 0.8);
        const wob = Math.sin(sphere.pulse * 2 + p.wobble) * 0.15;
        const rad = r * (p.radiusFactor + wob * 0.3) * (0.85 + charge * 0.3) * pulse;
        const px = cx + Math.cos(p.angle + sphere.rotation) * rad;
        const py = cy + Math.sin(p.angle + sphere.rotation) * rad * Math.cos(p.tilt * 0.4);
        const psize = p.size * (0.7 + charge * 0.9) * pulse;
        const alpha2 = 0.4 + charge * 0.5;

        ctx.shadowColor = `hsla(${HUE}, 100%, 80%, ${alpha2 * 0.6})`;
        ctx.shadowBlur = 12;
        ctx.beginPath();
        ctx.arc(px, py, psize, 0, Math.PI * 2);
        ctx.fillStyle = `hsla(${HUE + 10}, ${SAT}%, ${LIGHT + 20}%, ${alpha2})`;
        ctx.fill();
    }
    ctx.restore();

    // ---- Spiral energy bands ----
    const bands = 6;
    for (let i = 0; i < bands; i++) {
        const bandAngleOffset = (i / bands) * Math.PI * 2;
        const spin = sphere.rotation * (i % 2 === 0 ? 1 : -1.2) + i * 0.5;
        ctx.save();
        ctx.translate(cx, cy);
        ctx.rotate(spin + bandAngleOffset);
        ctx.beginPath();
        const bandR = r * (0.45 + i * 0.08) * pulse;
        for (let a = 0; a <= Math.PI * 1.8; a += 0.08) {
            const rr = bandR * (1 - a * 0.12);
            const x = Math.cos(a) * rr;
            const y = Math.sin(a) * rr * 0.85;
            if (a === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = `hsla(${HUE + i * 12}, ${SAT}%, ${LIGHT + 10}%, ${0.2 + charge * 0.35})`;
        ctx.lineWidth = 1.5 + charge * 1.8;
        ctx.shadowColor = `hsla(${HUE + i * 12}, 100%, 70%, ${0.3 + charge * 0.3})`;
        ctx.shadowBlur = 15;
        ctx.stroke();
        ctx.restore();
    }

    // ---- Core sphere ----
    const coreR = r * pulse;
    const coreGrad = ctx.createRadialGradient(
        cx - coreR * 0.25, cy - coreR * 0.3, coreR * 0.05,
        cx, cy, coreR
    );
    coreGrad.addColorStop(0, 'rgba(255, 255, 255, 0.98)');
    coreGrad.addColorStop(0.2, `hsla(${HUE}, ${SAT}%, ${LIGHT + 30}%, 0.95)`);
    coreGrad.addColorStop(0.5, `hsla(${HUE}, ${SAT}%, ${LIGHT + 10}%, 0.9)`);
    coreGrad.addColorStop(0.8, `hsla(${HUE}, ${SAT}%, ${LIGHT - 20}%, ${0.7 + charge * 0.2})`);
    coreGrad.addColorStop(1, `hsla(${HUE - 30}, ${SAT}%, ${LIGHT - 40}%, ${0.5 + charge * 0.3})`);

    ctx.beginPath();
    ctx.arc(cx, cy, coreR, 0, Math.PI * 2);
    ctx.fillStyle = coreGrad;
    ctx.shadowColor = `hsla(${HUE}, 100%, 70%, 0.8)`;
    ctx.shadowBlur = 30 + charge * 30;
    ctx.fill();

    // ---- Inner energy veins ----
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, coreR * 0.95, 0, Math.PI * 2);
    ctx.clip();

    for (let i = 0; i < 8; i++) {
        const off = sphere.rotation * (1.2 + i * 0.4) + i * 1.3;
        ctx.beginPath();
        for (let a = 0; a < Math.PI * 2; a += 0.1) {
            const rr = coreR * (0.15 + 0.75 * Math.abs(Math.sin(a * 2.5 + off)));
            const x = cx + Math.cos(a + off * 0.5) * rr;
            const y = cy + Math.sin(a + off * 0.5) * rr;
            if (a === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = `hsla(${HUE + 20}, 80%, 90%, ${0.04 + charge * 0.06})`;
        ctx.lineWidth = 1.5 + charge * 1.5;
        ctx.shadowColor = `hsla(${HUE}, 100%, 80%, ${0.05 + charge * 0.08})`;
        ctx.shadowBlur = 8;
        ctx.stroke();
    }

    // ---- Bright core flare ----
    const flare = ctx.createRadialGradient(cx - coreR * 0.15, cy - coreR * 0.2, 0, cx, cy, coreR * 0.5);
    flare.addColorStop(0, `hsla(${HUE}, 100%, 95%, ${0.3 + charge * 0.3})`);
    flare.addColorStop(1, 'rgba(255, 255, 255, 0)');
    ctx.fillStyle = flare;
    ctx.beginPath();
    ctx.arc(cx, cy, coreR * 0.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.restore();
    ctx.restore();
}

// ---- MAIN LOOP ----
function loop() {
    if (!running) return;

    if (handLandmarker && video.readyState >= 2 && video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;
        try {
            const results = handLandmarker.detectForVideo(video, video.currentTime * 1000);
            const landmarks = results.landmarks || [];
            updateTargetsFromHands(landmarks);

            // Draw everything
            drawBackground();

            // Draw hand skeletons
            for (const lm of landmarks) {
                drawHandSkeleton(lm, canvas.width, canvas.height);
            }

            step();
            drawSphere();

        } catch (_) { /* ignore */ }
    } else {
        // Still draw background even if no new frame
        drawBackground();
        step();
        drawSphere();
    }

    animationId = requestAnimationFrame(loop);
}

// ---- START BUTTON ----
startBtn.addEventListener('click', async () => {
    startBtn.disabled = true;
    startBtn.textContent = "Loading…";
    overlayErr.style.display = 'none';
    overlayErr.textContent = '';

    try {
        await startCamera();
        if (!handLandmarker) await initModel();
        overlay.classList.add('hidden');
        running = true;
        if (animationId) cancelAnimationFrame(animationId);
        loop();
    } catch (err) {
        console.error(err);
        overlayErr.textContent = "Couldn't access camera: " + (err?.message || "permission denied.");
        overlayErr.style.display = 'block';
        startBtn.disabled = false;
        startBtn.textContent = "Try Again";
    }
});

// ---- CLEANUP ----
window.addEventListener('beforeunload', () => {
    if (animationId) cancelAnimationFrame(animationId);
    running = false;
    if (video.srcObject) {
        video.srcObject.getTracks().forEach(t => t.stop());
    }
    if (handLandmarker) {
        handLandmarker.close();
        handLandmarker = null;
    }
});

console.log('🧿 Chakra Sphere ready — change the COLOR_PALETTE at the top to customize the sphere color (and the whole UI theme with it)!');