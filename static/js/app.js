/**
 * DrowsiGuard AI — Dashboard JavaScript
 * Handles real-time status polling, charts, video source management.
 */

// ─── State ───
let statusInterval = null;
let isVideoRunning = false;
let charts = { accuracy: null, loss: null };
let frameCount = 0;
let lastFrameTime = Date.now();

// ─── Initialize on load ───
document.addEventListener('DOMContentLoaded', () => {
    loadMetrics();
    loadSampleVideos();
    startStatusPolling();
});

// ─── Video Source Management ───

async function loadSampleVideos() {
    try {
        const response = await fetch('/api/sample_videos');
        const videos = await response.json();
        const select = document.getElementById('videoSourceSelect');

        // Group by scenario
        const scenarios = {};
        videos.forEach(v => {
            if (!scenarios[v.scenario]) scenarios[v.scenario] = [];
            scenarios[v.scenario].push(v);
        });

        // Add grouped options
        for (const [scenario, vids] of Object.entries(scenarios)) {
            const group = document.createElement('optgroup');
            group.label = `🎬 ${scenario.toUpperCase()}`;
            vids.slice(0, 5).forEach(v => { // Limit to 5 per scenario
                const opt = document.createElement('option');
                opt.value = v.path;
                opt.textContent = v.name;
                group.appendChild(opt);
            });
            select.appendChild(group);
        }
    } catch (e) {
        console.log('Could not load sample videos:', e);
    }
}

async function startVideo() {
    const select = document.getElementById('videoSourceSelect');
    const source = select.value;

    if (!source) {
        alert('Please select a video source');
        return;
    }

    try {
        const response = await fetch('/api/load_video', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ source: source })
        });
        const result = await response.json();

        if (result.success) {
            isVideoRunning = true;
            document.getElementById('videoOverlay').classList.add('hidden');
            // Force reload the video feed
            const feed = document.getElementById('videoFeed');
            feed.src = '/video_feed?' + Date.now();
        } else {
            alert('Failed to load video: ' + result.message);
        }
    } catch (e) {
        alert('Error starting video: ' + e.message);
    }
}

async function stopVideo() {
    try {
        await fetch('/api/stop_video', { method: 'POST' });
        isVideoRunning = false;
        document.getElementById('videoOverlay').classList.remove('hidden');
    } catch (e) {
        console.log('Error stopping video:', e);
    }
}

// ─── Status Polling ───

function startStatusPolling() {
    statusInterval = setInterval(fetchStatus, 300); // Poll every 300ms
}

async function fetchStatus() {
    try {
        const response = await fetch('/api/status');
        const status = await response.json();
        updateStatusUI(status);
    } catch (e) {
        // Silently fail — server might not be ready
    }
}

function updateStatusUI(status) {
    const isDrowsy = status.is_drowsy || false;

    // ─── Status Card ───
    const circle = document.getElementById('statusCircle');
    const icon = document.getElementById('statusIcon');
    const text = document.getElementById('statusText');
    const subtitle = document.getElementById('statusSubtitle');
    const card = document.getElementById('statusCard');

    if (isDrowsy) {
        circle.classList.add('drowsy');
        icon.textContent = '⚠';
        text.textContent = 'DROWSY';
        text.classList.add('drowsy');
        subtitle.textContent = 'Warning: Driver appears drowsy!';
        card.style.boxShadow = '0 0 30px rgba(248, 81, 73, 0.2)';
    } else {
        circle.classList.remove('drowsy');
        icon.textContent = '✓';
        text.textContent = 'ALERT';
        text.classList.remove('drowsy');
        subtitle.textContent = 'Driver appears awake and attentive';
        card.style.boxShadow = '';
    }

    // ─── Score Bar ───
    const score = (status.final_score || 0);
    const scorePercent = Math.min(100, Math.max(0, score * 100));
    document.getElementById('scoreFill').style.width = scorePercent + '%';
    document.getElementById('scoreValue').textContent = score.toFixed(2);

    // ─── Channel Scores ───
    updateChannel('cnn', status.cnn_score || 0);
    updateChannel('yawn', status.yawn_score || 0);
    updateChannel('head', status.head_score || 0);

    // ─── Gauges ───
    const mar = status.mar || 0;
    const pitch = status.head_pitch || 0;

    document.getElementById('marGauge').textContent = mar.toFixed(2);
    const marStatus = document.getElementById('marStatus');
    if (mar > 0.6) {
        marStatus.textContent = 'Yawning!';
        marStatus.className = 'gauge-status danger';
    } else if (mar > 0.4) {
        marStatus.textContent = 'Open';
        marStatus.className = 'gauge-status warning';
    } else {
        marStatus.textContent = 'Normal';
        marStatus.className = 'gauge-status normal';
    }

    document.getElementById('pitchGauge').textContent = pitch.toFixed(1) + '°';
    const pitchStatus = document.getElementById('pitchStatus');
    if (Math.abs(pitch) > 15) {
        pitchStatus.textContent = 'Nodding!';
        pitchStatus.className = 'gauge-status danger';
    } else if (Math.abs(pitch) > 10) {
        pitchStatus.textContent = 'Tilting';
        pitchStatus.className = 'gauge-status warning';
    } else {
        pitchStatus.textContent = 'Upright';
        pitchStatus.className = 'gauge-status normal';
    }

    // Yawn count
    const yawnCount = status.features?.yawn_count || 0;
    document.getElementById('yawnCountGauge').textContent = yawnCount;
    const yawnCountStatus = document.getElementById('yawnCountStatus');
    if (yawnCount >= 3) {
        yawnCountStatus.textContent = 'High!';
        yawnCountStatus.className = 'gauge-status danger';
    } else if (yawnCount >= 1) {
        yawnCountStatus.textContent = 'Some';
        yawnCountStatus.className = 'gauge-status warning';
    } else {
        yawnCountStatus.textContent = 'None';
        yawnCountStatus.className = 'gauge-status normal';
    }

    // Alert count
    const alertCount = status.alert_count || 0;
    document.getElementById('alertCountGauge').textContent = alertCount;
    const alertStatus = document.getElementById('alertCountStatus');
    if (alertCount > 5) {
        alertStatus.textContent = 'Critical!';
        alertStatus.className = 'gauge-status danger';
    } else if (alertCount > 0) {
        alertStatus.textContent = 'Active';
        alertStatus.className = 'gauge-status warning';
    } else {
        alertStatus.textContent = 'None';
        alertStatus.className = 'gauge-status normal';
    }

    // ─── FPS Badge ───
    const totalFrames = status.total_frames || 0;
    if (totalFrames !== frameCount) {
        const now = Date.now();
        const elapsed = (now - lastFrameTime) / 1000;
        if (elapsed > 0) {
            const fps = Math.round((totalFrames - frameCount) / elapsed);
            document.getElementById('fpsBadge').textContent = `FPS: ${fps > 0 ? fps : '--'}`;
        }
        frameCount = totalFrames;
        lastFrameTime = now;
    }
}

function updateChannel(name, score) {
    const fill = document.getElementById(name + 'Fill');
    const value = document.getElementById(name + 'Value');
    const channel = document.getElementById('channel' + name.charAt(0).toUpperCase() + name.slice(1));

    if (!fill || !value) return;

    fill.style.width = (score * 100) + '%';
    value.textContent = score.toFixed(2);

    // Highlight active channels
    if (channel) {
        if (score > 0.5) {
            channel.classList.add('active');
        } else {
            channel.classList.remove('active');
        }
    }
}

// ─── Charts & Metrics ───

async function loadMetrics() {
    try {
        const response = await fetch('/api/metrics');
        const metrics = await response.json();

        // Update model badge
        const modelBadge = document.getElementById('modelBadge');
        modelBadge.textContent = metrics.model_exists ? 'Model: Loaded ✓' : 'Model: Not Found';
        modelBadge.className = metrics.model_exists ? 'badge badge-info' : 'badge badge-secondary';

        // Training charts
        if (metrics.history) {
            createAccuracyChart(metrics.history);
            createLossChart(metrics.history);
        } else {
            showChartPlaceholder('accuracyChart', 'Train the model to see accuracy');
            showChartPlaceholder('lossChart', 'Train the model to see loss');
        }

        // Classification report info
        if (metrics.report) {
            document.getElementById('accuracyInfo').textContent =
                (metrics.report.accuracy * 100).toFixed(1) + '%';
            document.getElementById('f1Info').textContent =
                (metrics.report['weighted avg']?.['f1-score'] * 100 || 0).toFixed(1) + '%';
        }

        // Dataset info
        if (metrics.dataset) {
            const total = (metrics.dataset.drowsy || 0) + (metrics.dataset.non_drowsy || 0);
            document.getElementById('datasetInfo').textContent =
                `NTHU DDD (${total.toLocaleString()} frames)`;
        }

    } catch (e) {
        console.log('Could not load metrics:', e);
        showChartPlaceholder('accuracyChart', 'Start the server to see metrics');
        showChartPlaceholder('lossChart', 'Start the server to see metrics');
    }
}

function createAccuracyChart(history) {
    const ctx = document.getElementById('accuracyChart').getContext('2d');

    if (charts.accuracy) charts.accuracy.destroy();

    charts.accuracy = new Chart(ctx, {
        type: 'line',
        data: {
            labels: history.accuracy.map((_, i) => `${i + 1}`),
            datasets: [
                {
                    label: 'Training Accuracy',
                    data: history.accuracy,
                    borderColor: '#58a6ff',
                    backgroundColor: 'rgba(88, 166, 255, 0.1)',
                    borderWidth: 2.5,
                    fill: true,
                    tension: 0.4,
                    pointRadius: 3,
                    pointHoverRadius: 6,
                },
                {
                    label: 'Validation Accuracy',
                    data: history.val_accuracy,
                    borderColor: '#f0883e',
                    backgroundColor: 'rgba(240, 136, 62, 0.1)',
                    borderWidth: 2.5,
                    fill: true,
                    tension: 0.4,
                    pointRadius: 3,
                    pointHoverRadius: 6,
                }
            ]
        },
        options: getChartOptions('Accuracy', true)
    });
}

function createLossChart(history) {
    const ctx = document.getElementById('lossChart').getContext('2d');

    if (charts.loss) charts.loss.destroy();

    charts.loss = new Chart(ctx, {
        type: 'line',
        data: {
            labels: history.loss.map((_, i) => `${i + 1}`),
            datasets: [
                {
                    label: 'Training Loss',
                    data: history.loss,
                    borderColor: '#58a6ff',
                    backgroundColor: 'rgba(88, 166, 255, 0.1)',
                    borderWidth: 2.5,
                    fill: true,
                    tension: 0.4,
                    pointRadius: 3,
                    pointHoverRadius: 6,
                },
                {
                    label: 'Validation Loss',
                    data: history.val_loss,
                    borderColor: '#f0883e',
                    backgroundColor: 'rgba(240, 136, 62, 0.1)',
                    borderWidth: 2.5,
                    fill: true,
                    tension: 0.4,
                    pointRadius: 3,
                    pointHoverRadius: 6,
                }
            ]
        },
        options: getChartOptions('Loss', false)
    });
}

function getChartOptions(title, isAccuracy) {
    return {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
            legend: {
                labels: {
                    color: '#8b949e',
                    font: { family: 'Inter', size: 11 },
                    padding: 15,
                    usePointStyle: true,
                    pointStyleWidth: 10,
                }
            },
            tooltip: {
                backgroundColor: '#21262d',
                titleColor: '#e6edf3',
                bodyColor: '#8b949e',
                borderColor: '#30363d',
                borderWidth: 1,
                cornerRadius: 8,
                padding: 10,
                titleFont: { family: 'Inter', weight: '600' },
                bodyFont: { family: 'Inter' },
            }
        },
        scales: {
            x: {
                title: { display: true, text: 'Epoch', color: '#8b949e', font: { family: 'Inter', size: 11 } },
                ticks: { color: '#6e7681', font: { family: 'Inter', size: 10 } },
                grid: { color: 'rgba(48, 54, 61, 0.5)' },
            },
            y: {
                title: { display: true, text: title, color: '#8b949e', font: { family: 'Inter', size: 11 } },
                ticks: { color: '#6e7681', font: { family: 'Inter', size: 10 } },
                grid: { color: 'rgba(48, 54, 61, 0.5)' },
                min: isAccuracy ? 0 : undefined,
                max: isAccuracy ? 1 : undefined,
            }
        },
        interaction: {
            intersect: false,
            mode: 'index',
        },
    };
}

function showChartPlaceholder(canvasId, message) {
    const canvas = document.getElementById(canvasId);
    const ctx = canvas.getContext('2d');
    const rect = canvas.parentElement.getBoundingClientRect();

    canvas.width = rect.width || 400;
    canvas.height = rect.height || 200;

    ctx.fillStyle = '#161b22';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#6e7681';
    ctx.font = '14px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(message, canvas.width / 2, canvas.height / 2);
}
