/**
 * DerivCalc — Client-side JavaScript
 * Handles drag-drop upload, image preview, AJAX prediction, and results rendering.
 */

(function () {
    "use strict";

    // DOM refs
    const uploadZone = document.getElementById("uploadZone");
    const fileInput = document.getElementById("fileInput");
    const previewContainer = document.getElementById("previewContainer");
    const previewImage = document.getElementById("previewImage");
    const clearBtn = document.getElementById("clearBtn");
    const predictBtn = document.getElementById("predictBtn");
    const resultsSection = document.getElementById("resultsSection");
    const errorSection = document.getElementById("errorSection");
    const errorMessage = document.getElementById("errorMessage");
    const retryBtn = document.getElementById("retryBtn");

    let selectedFile = null;

    // ---- Upload Zone Click → trigger file input ----
    uploadZone.addEventListener("click", () => fileInput.click());

    // ---- File input change ----
    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    // ---- Drag & Drop ----
    uploadZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        uploadZone.classList.add("drag-over");
    });

    uploadZone.addEventListener("dragleave", () => {
        uploadZone.classList.remove("drag-over");
    });

    uploadZone.addEventListener("drop", (e) => {
        e.preventDefault();
        uploadZone.classList.remove("drag-over");
        if (e.dataTransfer.files.length > 0) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    // ---- Handle selected file ----
    function handleFile(file) {
        const ext = file.name.split(".").pop().toLowerCase();
        if (!["png", "jpg", "jpeg", "bmp"].includes(ext)) {
            showError("Unsupported file format. Please use PNG, JPG, or BMP.");
            return;
        }

        selectedFile = file;
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
            uploadZone.style.display = "none";
            previewContainer.style.display = "block";
            resultsSection.style.display = "none";
            errorSection.style.display = "none";
        };
        reader.readAsDataURL(file);
    }

    // ---- Clear ----
    clearBtn.addEventListener("click", () => {
        resetUpload();
    });

    function resetUpload() {
        selectedFile = null;
        fileInput.value = "";
        previewImage.src = "";
        previewContainer.style.display = "none";
        uploadZone.style.display = "block";
        resultsSection.style.display = "none";
        errorSection.style.display = "none";
    }

    // ---- Predict ----
    predictBtn.addEventListener("click", () => {
        if (!selectedFile) return;
        submitPrediction();
    });

    async function submitPrediction() {
        const btnText = predictBtn.querySelector(".btn-text");
        const btnLoader = predictBtn.querySelector(".btn-loader");

        // Loading state
        btnText.style.display = "none";
        btnLoader.style.display = "flex";
        predictBtn.disabled = true;
        resultsSection.style.display = "none";
        errorSection.style.display = "none";

        const formData = new FormData();
        formData.append("image", selectedFile);

        try {
            const response = await fetch("/predict", {
                method: "POST",
                body: formData,
            });

            const data = await response.json();

            if (!response.ok || data.error) {
                showError(data.error || "An unexpected error occurred.");
                return;
            }

            renderResults(data);
        } catch (err) {
            showError("Network error. Please ensure the server is running.");
        } finally {
            btnText.style.display = "flex";
            btnLoader.style.display = "none";
            predictBtn.disabled = false;
        }
    }

    // ---- Render Results ----
    function renderResults(data) {
        document.getElementById("predictedEquation").textContent = data.predicted_equation || "—";
        document.getElementById("cleanedEquation").textContent = data.cleaned_equation || "—";
        document.getElementById("derivativeResult").textContent = data.derivative || "0";
        document.getElementById("symbolCount").textContent = data.num_symbols + " symbol" + (data.num_symbols !== 1 ? "s" : "");

        // Symbol chips
        const list = document.getElementById("symbolsList");
        list.innerHTML = "";

        if (data.symbols && data.symbols.length > 0) {
            data.symbols.forEach((sym, idx) => {
                const chip = document.createElement("div");
                chip.className = "symbol-chip";

                const confPct = (sym.confidence * 100).toFixed(1);
                let confClass = "symbol-conf-low";
                if (sym.confidence >= 0.85) confClass = "symbol-conf-high";
                else if (sym.confidence >= 0.55) confClass = "symbol-conf-mid";

                chip.innerHTML =
                    '<span class="symbol-char">' + escapeHtml(sym.symbol) + '</span>' +
                    '<span class="symbol-conf ' + confClass + '">' + confPct + '%</span>';

                list.appendChild(chip);
            });
        }

        resultsSection.style.display = "block";
        errorSection.style.display = "none";

        // Scroll into view
        resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    // ---- Error ----
    function showError(msg) {
        errorMessage.textContent = msg;
        errorSection.style.display = "block";
        resultsSection.style.display = "none";
    }

    retryBtn.addEventListener("click", () => {
        resetUpload();
    });

    // ---- Utilities ----
    function escapeHtml(text) {
        const div = document.createElement("div");
        div.textContent = text;
        return div.innerHTML;
    }

    // ---- Three.js Background Shader ----
    function initShaderBackground() {
        const container = document.getElementById('shader-bg');
        if (!container || typeof THREE === 'undefined') return;

        const scene = new THREE.Scene();
        const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
        const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
        renderer.setSize(window.innerWidth, window.innerHeight);
        container.appendChild(renderer.domElement);

        const material = new THREE.ShaderMaterial({
            uniforms: {
                iTime: { value: 0 },
                iResolution: { value: new THREE.Vector2(window.innerWidth, window.innerHeight) }
            },
            vertexShader: `
                void main() {
                    gl_Position = vec4(position, 1.0);
                }
            `,
            fragmentShader: `
                uniform float iTime;
                uniform vec2 iResolution;

                #define NUM_OCTAVES 3

                float rand(vec2 n) {
                    return fract(sin(dot(n, vec2(12.9898, 4.1414))) * 43758.5453);
                }

                float noise(vec2 p) {
                    vec2 ip = floor(p);
                    vec2 u = fract(p);
                    u = u*u*(3.0-2.0*u);

                    float res = mix(
                        mix(rand(ip), rand(ip + vec2(1.0, 0.0)), u.x),
                        mix(rand(ip + vec2(0.0, 1.0)), rand(ip + vec2(1.0, 1.0)), u.x), u.y);
                    return res * res;
                }

                float fbm(vec2 x) {
                    float v = 0.0;
                    float a = 0.3;
                    vec2 shift = vec2(100.0);
                    mat2 rot = mat2(cos(0.5), sin(0.5), -sin(0.5), cos(0.5));
                    for (int i = 0; i < NUM_OCTAVES; ++i) {
                        v += a * noise(x);
                        x = rot * x * 2.0 + shift;
                        a *= 0.4;
                    }
                    return v;
                }

                void main() {
                    vec2 shake = vec2(sin(iTime * 1.2) * 0.005, cos(iTime * 2.1) * 0.005);
                    vec2 p = ((gl_FragCoord.xy + shake * iResolution.xy) - iResolution.xy * 0.5) / iResolution.y * mat2(6.0, -4.0, 4.0, 6.0);
                    vec2 v;
                    vec4 o = vec4(0.0);

                    float f = 2.0 + fbm(p + vec2(iTime * 5.0, 0.0)) * 0.5;

                    for (float i = 0.0; i < 35.0; i++) {
                        v = p + cos(i * i + (iTime + p.x * 0.08) * 0.025 + i * vec2(13.0, 11.0)) * 3.5 + vec2(sin(iTime * 3.0 + i) * 0.003, cos(iTime * 3.5 - i) * 0.003);
                        float tailNoise = fbm(v + vec2(iTime * 0.5, i)) * 0.3 * (1.0 - (i / 35.0));
                        vec4 auroraColors = vec4(
                            0.1 + 0.3 * sin(i * 0.2 + iTime * 0.4),
                            0.3 + 0.5 * cos(i * 0.3 + iTime * 0.5),
                            0.7 + 0.3 * sin(i * 0.4 + iTime * 0.3),
                            1.0
                        );
                        vec4 currentContribution = auroraColors * exp(sin(i * i + iTime * 0.8)) / length(max(v, vec2(v.x * f * 0.015, v.y * 1.5)));
                        float thinnessFactor = smoothstep(0.0, 1.0, i / 35.0) * 0.6;
                        o += currentContribution * (1.0 + tailNoise * 0.8) * thinnessFactor;
                    }

                    o = pow(max(o / 100.0, 0.0), vec4(1.6));
                    
                    // WebGL1 safe tanh equivalent
                    vec4 exp2x = exp(2.0 * o);
                    o = (exp2x - 1.0) / (exp2x + 1.0);
                    
                    gl_FragColor = o * 1.5;
                }
            `
        });

        const geometry = new THREE.PlaneGeometry(2, 2);
        const mesh = new THREE.Mesh(geometry, material);
        scene.add(mesh);

        // Remove absolute black background from the shader if it occludes the actual document background
        // but the shader sets its own colors

        function animate() {
            material.uniforms.iTime.value += 0.016;
            renderer.render(scene, camera);
            requestAnimationFrame(animate);
        }
        animate();

        window.addEventListener('resize', () => {
            renderer.setSize(window.innerWidth, window.innerHeight);
            material.uniforms.iResolution.value.set(window.innerWidth, window.innerHeight);
        });
    }

    // Initialize background when DOM is ready
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', initShaderBackground);
    } else {
        initShaderBackground();
    }
})();
