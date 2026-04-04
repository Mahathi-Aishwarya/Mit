"""
TreeSight Landing Page
3D Earth Globe with satellite orbit + AI Chat
"""
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="TreeSight", page_icon="🌳", layout="wide", initial_sidebar_state="collapsed")

# Hide Streamlit chrome but keep page nav functional
st.markdown("""<style>
    .stApp { background-color: #000; }
    #MainMenu, footer, header { display: none !important; }
    [data-testid="collapsedControl"] { display: none !important; }
    .block-container { padding: 0 !important; max-width: 100% !important; }
    [data-testid="stVerticalBlock"] { gap: 0 !important; }
    [data-testid="stSidebar"] { display: none !important; }
</style>""", unsafe_allow_html=True)

import os
GROQ_KEY = os.environ.get("GROQ_API_KEY", "")

# Floating pill nav - same style as other pages, using pure HTML links
st.markdown("""<style>
    [data-testid="stSidebarNav"] { display: none !important; }
    [data-testid="stPageLink"] { display: none !important; }
    .pill-nav {
        position: fixed; top: 0.8rem; left: 50%; transform: translateX(-50%); z-index: 9999;
        display: flex; align-items: center; gap: 0.25rem;
        padding: 0.3rem 0.35rem;
        background: rgba(10,14,20,0.75);
        backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 50px;
        box-shadow: 0 4px 24px rgba(0,0,0,0.4);
    }
    .pill-nav a, .pill-nav span {
        font-size: 0.76rem; font-weight: 500; padding: 0.4rem 1rem;
        border-radius: 50px; text-decoration: none; transition: all 0.2s;
    }
    .pill-nav a { color: #5a6a7a; background: transparent; border: 1px solid transparent; }
    .pill-nav a:hover { color: #a8e6cf; background: rgba(168,230,207,0.06); }
    .pill-nav span.active {
        color: #a8e6cf; background: rgba(168,230,207,0.1);
        border: 1px solid rgba(168,230,207,0.15);
    }
</style>
<div class="pill-nav">
    <span class="active">Home</span>
    <a href="/Dashboard">Dashboard</a>
    <a href="/Proof_of_Concept">Proof of Concept</a>
</div>
""", unsafe_allow_html=True)

components.html("""
<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { background: #000; color: #fff; font-family: 'Inter', -apple-system, sans-serif; overflow-x: hidden; }

/* Nav is handled by Streamlit outside the iframe */

/* HERO */
.hero {
    min-height: 100vh; display: flex; align-items: center;
    position: relative; overflow: hidden;
}
.hero-content {
    position: relative; z-index: 10;
    display: flex; align-items: center; width: 100%;
    padding: 0 4%;
}
.hero-left { flex: 1; max-width: 520px; padding: 0 1.5rem; }
.hero-right { flex: 1.3; display: flex; justify-content: center; position: relative; min-height: 500px; }

@media (max-width: 1024px) {
    .hero-content { flex-direction: column; padding-top: 5rem; }
    .hero-left { max-width: 100%; text-align: center; padding: 0 1rem; }
    .hero-right { min-height: 350px; width: 100%; }
    .hero h1 { font-size: 2.2rem !important; }
    .chat-container { max-width: 100% !important; margin: 0 auto; }
}
@media (max-width: 480px) {
    .hero h1 { font-size: 1.7rem !important; }
    .hero-sub { font-size: 0.82rem !important; }
}

.hero-badge {
    display: inline-flex; align-items: center; gap: 0.35rem;
    background: rgba(168,230,207,0.06); border: 1px solid rgba(168,230,207,0.12);
    padding: 0.25rem 0.7rem; border-radius: 20px; font-size: 0.68rem;
    color: #a8e6cf; margin-bottom: 1rem; font-weight: 500;
}
.hero-badge .dot { width: 5px; height: 5px; border-radius: 50%; background: #51cf66; animation: pulse 2s infinite; }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.3} }

.hero h1 {
    font-size: 3rem; font-weight: 800; line-height: 1.08;
    letter-spacing: -1.5px; margin-bottom: 0.8rem;
}
.green { color: #a8e6cf; } .white { color: #e2e8f0; } .dim { color: #3a4a5a; }
.hero-sub { font-size: 0.88rem; color: #4a5a6a; line-height: 1.55; margin-bottom: 1.5rem; max-width: 420px; }

/* CHAT */
.chat-container { position: relative; max-width: 440px; }
.chat-input-wrapper {
    display: flex; align-items: center; gap: 0.4rem;
    background: rgba(255,255,255,0.03); border: 1px solid rgba(168,230,207,0.1);
    border-radius: 10px; padding: 0.4rem 0.6rem; transition: all 0.3s;
}
.chat-input-wrapper:focus-within {
    border-color: rgba(168,230,207,0.35); background: rgba(255,255,255,0.05);
    box-shadow: 0 0 25px rgba(168,230,207,0.06);
}
.chat-input {
    flex: 1; background: none; border: none; color: #e2e8f0;
    font-size: 0.82rem; outline: none; padding: 0.35rem; font-family: inherit;
}
.chat-input::placeholder { color: #2a3a4a; }
.chat-send {
    background: linear-gradient(135deg, #1a472a, #2d5a3f);
    border: none; color: #a8e6cf; width: 32px; height: 32px;
    border-radius: 8px; cursor: pointer; display: flex;
    align-items: center; justify-content: center; flex-shrink: 0;
}
.chat-send:hover { background: linear-gradient(135deg, #2d5a3f, #3a6e50); }
.chat-response {
    margin-top: 0.6rem; padding: 0.7rem 0.9rem;
    background: rgba(168,230,207,0.04); border: 1px solid rgba(168,230,207,0.08);
    border-radius: 8px; font-size: 0.78rem; color: #7a8a9a;
    line-height: 1.5; display: none; max-height: 140px; overflow-y: auto;
}
.chat-response.visible { display: block; animation: fadeIn 0.3s ease; }
@keyframes fadeIn { from{opacity:0;transform:translateY(4px)} to{opacity:1;transform:translateY(0)} }

/* GLOBE */
#globe-container { width: 100%; height: 100%; min-height: 500px; position: relative; }
@media (max-width: 1024px) { #globe-container { min-height: 350px; } }

/* STATS */
.stats-bar {
    position: absolute; bottom: 0; left: 0; right: 0; z-index: 20;
    display: flex; justify-content: center; gap: 2rem;
    padding: 1.2rem 1.5rem;
    background: linear-gradient(transparent, rgba(0,0,0,0.95));
}
.stat { text-align: center; }
.stat-value { font-size: 1.5rem; font-weight: 800; color: #a8e6cf; letter-spacing: -0.5px; }
.stat-label { font-size: 0.62rem; color: #3a4a5a; text-transform: uppercase; letter-spacing: 1.5px; margin-top: 0.15rem; }
@media (max-width: 768px) {
    .stats-bar { gap: 1rem; padding: 0.8rem 1rem; }
    .stat-value { font-size: 1.1rem; }
    .stat-label { font-size: 0.55rem; }
}

/* PARTICLES */
.particles { position: fixed; top:0; left:0; width:100%; height:100%; pointer-events:none; z-index:1; }
.particle {
    position: absolute; width: 1.5px; height: 1.5px;
    background: rgba(168,230,207,0.12); border-radius: 50%;
    animation: float linear infinite;
}
@keyframes float { from{transform:translateY(100vh);opacity:0} 10%{opacity:0.8} 90%{opacity:0.8} to{transform:translateY(-5vh);opacity:0} }
</style>
</head>
<body>

<!-- Nav handled by Streamlit above the iframe -->

<!-- PARTICLES -->
<div class="particles" id="particles"></div>

<!-- HERO -->
<section class="hero">
    <div class="hero-content">
        <div class="hero-left">
            <div class="hero-badge"><div class="dot"></div> Satellite-Powered AI Platform</div>
            <h1>
                <span class="white">Urban</span> <span class="green">Tree Equity</span><br>
                <span class="dim">Auditor for</span> <span class="white">Pune</span>
            </h1>
            <p class="hero-sub">
                Sentinel-2 satellite imagery fused with socioeconomic data to identify
                where a single tree makes the greatest environmental and social impact.
            </p>
            <div class="chat-container">
                <div class="chat-input-wrapper">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#2a3a4a" stroke-width="2">
                        <path d="M21 15a2 2 0 01-2 2H7l-4 4V5a2 2 0 012-2h14a2 2 0 012 2z"/>
                    </svg>
                    <input type="text" class="chat-input" id="chatInput"
                           placeholder="Ask about Pune's tree equity...">
                    <button class="chat-send" onclick="sendChat()" id="sendBtn">
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                            <line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/>
                        </svg>
                    </button>
                </div>
                <div class="chat-response" id="chatResponse"></div>
            </div>
        </div>
        <div class="hero-right">
            <div id="globe-container"></div>
        </div>
    </div>
    <div class="stats-bar">
        <div class="stat"><div class="stat-value">58</div><div class="stat-label">PMC Wards</div></div>
        <div class="stat"><div class="stat-value">10m</div><div class="stat-label">Resolution</div></div>
        <div class="stat"><div class="stat-value">6</div><div class="stat-label">Data Layers</div></div>
        <div class="stat"><div class="stat-value">AI</div><div class="stat-label">Optimized</div></div>
    </div>
</section>

<!-- THREE.JS -->
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
// Particles
const particlesEl = document.getElementById('particles');
for (let i = 0; i < 30; i++) {
    const p = document.createElement('div');
    p.className = 'particle';
    p.style.left = Math.random()*100+'%';
    p.style.animationDuration = (18+Math.random()*25)+'s';
    p.style.animationDelay = Math.random()*15+'s';
    particlesEl.appendChild(p);
}

// THREE.JS Globe with real Earth texture
const container = document.getElementById('globe-container');
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, container.clientWidth/Math.max(container.clientHeight,400), 0.1, 1000);
camera.position.z = 2.8;

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setSize(container.clientWidth, Math.max(container.clientHeight, 400));
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
container.appendChild(renderer.domElement);

// Helper: lat/lon to 3D position on sphere
function latLonToVec3(lat, lon, radius) {
    const phi = (90 - lat) * Math.PI / 180;
    const theta = (lon + 180) * Math.PI / 180;
    return new THREE.Vector3(
        -radius * Math.sin(phi) * Math.cos(theta),
        radius * Math.cos(phi),
        radius * Math.sin(phi) * Math.sin(theta)
    );
}

// Texture loader
const textureLoader = new THREE.TextureLoader();

// Earth - high quality sphere
const earthGeo = new THREE.SphereGeometry(1, 96, 96);

// Load textures - NASA Blue Marble day + night + specular + bump
const earthDayTex = textureLoader.load('https://unpkg.com/three-globe@2.31.1/example/img/earth-blue-marble.jpg');
const earthNightTex = textureLoader.load('https://unpkg.com/three-globe@2.31.1/example/img/earth-night.jpg');
const earthBumpTex = textureLoader.load('https://unpkg.com/three-globe@2.31.1/example/img/earth-topology.png');
const earthSpecTex = textureLoader.load('https://unpkg.com/three-globe@2.31.1/example/img/earth-water.png');

// Custom shader for day/night blend
const earthMat = new THREE.ShaderMaterial({
    uniforms: {
        dayTexture: { value: earthDayTex },
        nightTexture: { value: earthNightTex },
        sunDirection: { value: new THREE.Vector3(1, 0.3, 0.5).normalize() },
    },
    vertexShader: `
        varying vec2 vUv;
        varying vec3 vNormal;
        varying vec3 vPosition;
        void main() {
            vUv = uv;
            vNormal = normalize(normalMatrix * normal);
            vPosition = (modelMatrix * vec4(position, 1.0)).xyz;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
    `,
    fragmentShader: `
        uniform sampler2D dayTexture;
        uniform sampler2D nightTexture;
        uniform vec3 sunDirection;
        varying vec2 vUv;
        varying vec3 vNormal;
        varying vec3 vPosition;
        void main() {
            float sunIntensity = dot(vNormal, sunDirection);
            float mixFactor = smoothstep(-0.1, 0.2, sunIntensity);
            vec4 dayColor = texture2D(dayTexture, vUv);
            vec4 nightColor = texture2D(nightTexture, vUv);
            // Brighten day side slightly
            dayColor.rgb *= 1.1;
            // Make night side city lights glow
            nightColor.rgb *= 1.5;
            gl_FragColor = mix(nightColor, dayColor, mixFactor);
        }
    `,
});
const earth = new THREE.Mesh(earthGeo, earthMat);

// Earth axial tilt (23.5 degrees)
earth.rotation.x = 0.41;
// Rotate to show India facing camera
earth.rotation.y = -1.25;
scene.add(earth);

// Cloud layer
const cloudGeo = new THREE.SphereGeometry(1.008, 64, 64);
const cloudTex = textureLoader.load('https://unpkg.com/three-globe@2.31.1/example/img/earth-water.png');
const cloudMat = new THREE.MeshPhongMaterial({
    map: cloudTex,
    transparent: true,
    opacity: 0.08,
    depthWrite: false,
    color: 0xffffff,
});
const clouds = new THREE.Mesh(cloudGeo, cloudMat);
earth.add(clouds);

// Atmosphere - double layer for depth
const atmosInner = new THREE.SphereGeometry(1.04, 64, 64);
const atmosOuter = new THREE.SphereGeometry(1.15, 64, 64);
const atmosShader = {
    vertexShader: `varying vec3 vNormal; void main(){vNormal=normalize(normalMatrix*normal);gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}`,
    fragmentShader: `varying vec3 vNormal; uniform float intensity; uniform vec3 glowColor;
        void main(){float i=pow(0.65-dot(vNormal,vec3(0,0,1)),2.0);gl_FragColor=vec4(glowColor,1.0)*i*intensity;}`,
};
// Inner glow - blue
const atmosMat1 = new THREE.ShaderMaterial({
    ...atmosShader,
    uniforms: { intensity: {value: 0.4}, glowColor: {value: new THREE.Color(0.3,0.6,1.0)} },
    blending: THREE.AdditiveBlending, side: THREE.BackSide, transparent: true,
});
scene.add(new THREE.Mesh(atmosInner, atmosMat1));
// Outer glow - lighter
const atmosMat2 = new THREE.ShaderMaterial({
    ...atmosShader,
    uniforms: { intensity: {value: 0.15}, glowColor: {value: new THREE.Color(0.4,0.7,1.0)} },
    blending: THREE.AdditiveBlending, side: THREE.BackSide, transparent: true,
});
scene.add(new THREE.Mesh(atmosOuter, atmosMat2));

// Pune marker - positioned correctly using lat/lon conversion
const punePos = latLonToVec3(18.53, 73.85, 1.02);
const markerGroup = new THREE.Group();

// Glowing point
const mGeo = new THREE.SphereGeometry(0.012, 16, 16);
const mMat = new THREE.MeshBasicMaterial({ color: 0x00ff88 });
const marker = new THREE.Mesh(mGeo, mMat);
marker.position.copy(punePos);
markerGroup.add(marker);

// Pulse rings (multiple for glow effect)
for (let i = 0; i < 3; i++) {
    const rGeo = new THREE.RingGeometry(0.015 + i*0.012, 0.02 + i*0.012, 32);
    const rMat = new THREE.MeshBasicMaterial({
        color: 0x00ff88, transparent: true, opacity: 0.5 - i*0.15, side: THREE.DoubleSide
    });
    const ring = new THREE.Mesh(rGeo, rMat);
    ring.position.copy(punePos);
    ring.lookAt(new THREE.Vector3(0,0,0));
    ring.userData = { baseScale: 1, phaseOffset: i * 0.7 };
    markerGroup.add(ring);
}

// Label line from Pune going outward
const lineGeo = new THREE.BufferGeometry().setFromPoints([
    punePos, punePos.clone().multiplyScalar(1.18)
]);
const lineMat = new THREE.LineBasicMaterial({ color: 0x00ff88, transparent: true, opacity: 0.4 });
markerGroup.add(new THREE.Line(lineGeo, lineMat));

earth.add(markerGroup);

// Satellite - more detailed
const satOrbitR = 1.5;
const satGroup = new THREE.Group();
// Main body
const satBody = new THREE.Mesh(
    new THREE.BoxGeometry(0.04, 0.025, 0.025),
    new THREE.MeshPhongMaterial({color:0xcccccc, emissive:0x444444, specular:0x888888, shininess:80})
);
satGroup.add(satBody);
// Antenna
const antenna = new THREE.Mesh(
    new THREE.CylinderGeometry(0.002, 0.002, 0.03),
    new THREE.MeshPhongMaterial({color:0xdddddd})
);
antenna.position.y = 0.025; satGroup.add(antenna);
// Solar panels - blue with metallic look
const panelMat = new THREE.MeshPhongMaterial({color:0x2244aa, emissive:0x111144, specular:0x4466cc, shininess:60});
const panelGeo = new THREE.BoxGeometry(0.08, 0.002, 0.03);
const pL = new THREE.Mesh(panelGeo, panelMat); pL.position.x=-0.06; satGroup.add(pL);
const pR = new THREE.Mesh(panelGeo, panelMat); pR.position.x=0.06; satGroup.add(pR);
// Blinking light on satellite
const blinkGeo = new THREE.SphereGeometry(0.004, 8, 8);
const blinkMat = new THREE.MeshBasicMaterial({color:0xff0000});
const blink = new THREE.Mesh(blinkGeo, blinkMat);
blink.position.set(0, 0.015, 0.015); satGroup.add(blink);
scene.add(satGroup);

// Orbit path - dotted effect
const orbitPts = [];
for(let i=0;i<=200;i++){
    const a=(i/200)*Math.PI*2;
    orbitPts.push(new THREE.Vector3(
        satOrbitR*Math.cos(a),
        satOrbitR*Math.sin(a)*0.35,
        satOrbitR*Math.sin(a)*Math.cos(0.25)
    ));
}
scene.add(new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(orbitPts),
    new THREE.LineDashedMaterial({color:0xa8e6cf, transparent:true, opacity:0.08, dashSize:0.05, gapSize:0.03})
));

// Star field background
const starGeo = new THREE.BufferGeometry();
const starVerts = [];
for(let i=0; i<2000; i++){
    const r = 50 + Math.random()*50;
    const theta = Math.random()*Math.PI*2;
    const phi = Math.acos(2*Math.random()-1);
    starVerts.push(r*Math.sin(phi)*Math.cos(theta), r*Math.cos(phi), r*Math.sin(phi)*Math.sin(theta));
}
starGeo.setAttribute('position', new THREE.Float32BufferAttribute(starVerts, 3));
const starMat = new THREE.PointsMaterial({color:0xffffff, size:0.15, transparent:true, opacity:0.6});
scene.add(new THREE.Points(starGeo, starMat));

// Lighting - realistic sun
scene.add(new THREE.AmbientLight(0x222233, 0.4));
const sun = new THREE.DirectionalLight(0xfff5e0, 1.4);
sun.position.set(5, 1.5, 3);
scene.add(sun);
// Subtle rim light
const rim = new THREE.DirectionalLight(0x4488cc, 0.3);
rim.position.set(-3, 0, -2);
scene.add(rim);

// Animate
let t = 0;
function animate(){
    requestAnimationFrame(animate);
    t += 0.002;

    // Slow earth rotation
    earth.rotation.y += 0.0006;
    // Cloud layer rotates slightly faster
    clouds.rotation.y += 0.0002;

    // Satellite orbit
    const sa = t*1.5;
    satGroup.position.set(
        satOrbitR*Math.cos(sa),
        satOrbitR*Math.sin(sa)*0.35,
        satOrbitR*Math.sin(sa)*Math.cos(0.25)
    );
    satGroup.lookAt(earth.position);
    // Satellite blink
    blinkMat.color.setHex(Math.sin(t*20) > 0 ? 0xff0000 : 0x330000);

    // Pune marker pulse rings
    markerGroup.children.forEach(child => {
        if(child.userData && child.userData.baseScale !== undefined){
            const s = 1 + 0.6*Math.sin(t*5 + child.userData.phaseOffset);
            child.scale.set(s,s,1);
            child.material.opacity = (0.5 - child.userData.phaseOffset*0.1) * (1 - 0.4*Math.sin(t*5 + child.userData.phaseOffset));
        }
    });

    renderer.render(scene, camera);
}
animate();

window.addEventListener('resize', () => {
    camera.aspect = container.clientWidth/Math.max(container.clientHeight,400);
    camera.updateProjectionMatrix();
    renderer.setSize(container.clientWidth, Math.max(container.clientHeight,400));
});

// Chat with Groq
const GROQ_KEY = '""" + GROQ_KEY + """';
async function sendChat(){
    const input=document.getElementById('chatInput'), resp=document.getElementById('chatResponse');
    const msg=input.value.trim(); if(!msg) return;
    resp.className='chat-response visible';
    resp.innerHTML='<span style="color:#a8e6cf">Analyzing...</span>';
    try{
        const r=await fetch('https://api.groq.com/openai/v1/chat/completions',{method:'POST',
            headers:{'Content-Type':'application/json','Authorization':'Bearer '+GROQ_KEY},
            body:JSON.stringify({model:'llama3-8b-8192',messages:[
                {role:'system',content:'You are TreeSight AI. You have analyzed 58 Pune Municipal Corporation wards using Sentinel-2 satellite imagery and socioeconomic data. Here is the REAL data from our analysis:\\n\\nCity averages: NDVI=0.157 (low), Surface Temp=29.1C, Vegetation=31%, Built-up=35%\\n\\nTop 10 priority zones (highest need for trees):\\n1. Bhavani Peth: score=1.00, NDVI=0.086, temp=30.2C, veg=7%, built=71%, needs 285 trees\\n2. Kondhva Kh-Mithanagar: score=0.88, NDVI=0.095, veg=10%, built=64%, needs 500 trees\\n3. Fursungi: score=0.85, NDVI=0.127, temp=30.5C, veg=20%, built=49%\\n4. Yerwada: score=0.85, NDVI=0.097, veg=12%, built=65%, needs 380 trees\\n5. Dhankawadi-Ambegaon: score=0.82, NDVI=0.098, veg=9%, built=64%\\n6. Kasewadi-Lohiyanagar: score=0.79, NDVI=0.108, built=56%\\n7. Shaniwarwada-Kasba Peth: score=0.78, NDVI=0.092, built=68%\\n8. East Kharadi-Wagholi: score=0.78, NDVI=0.144, temp=31.0C\\n9. Lohegaon-Vimannagar: score=0.78, NDVI=0.154, temp=31.5C (hottest)\\n10. West Kharadi-Vadgaon Sheri: score=0.76\\n\\nAnswer questions using THIS data. Be specific with numbers. Keep answers to 2-3 sentences.'},
                {role:'user',content:msg}],max_tokens:200})});
        const d=await r.json();
        resp.innerHTML='<span style="color:#a8e6cf;font-weight:600;">TreeSight AI:</span> '+d.choices[0].message.content;
    }catch(e){resp.innerHTML='<span style="color:#ff6b6b;">Connection error. Try again.</span>';}
    input.value='';
}
document.getElementById('chatInput').addEventListener('keypress',e=>{if(e.key==='Enter')sendChat();});
</script>
</body>
</html>
""", height=850, scrolling=False)
