const video = document.getElementById('video');
const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');
const startButton = document.getElementById('startButton');
const videoPlaceholder = document.getElementById('videoPlaceholder');

const statusText = document.getElementById('statusText');
const fatigueScore = document.getElementById('fatigueScore');
const fatigueBar = document.getElementById('fatigueBar');
const leftEarValue = document.getElementById('leftEarValue');
const rightEarValue = document.getElementById('rightEarValue');
const mouthValue = document.getElementById('mouthValue');
const closedFramesValue = document.getElementById('closedFramesValue');
const insightList = document.getElementById('insightList');

const LEFT_EYE = [33, 160, 158, 133, 153, 144];
const RIGHT_EYE = [362, 385, 387, 263, 373, 380];
const MOUTH = [78, 13, 308, 14];

const EAR_CLOSED_THRESHOLD = 0.21;
const EAR_DROWSY_THRESHOLD = 0.245;
const MOUTH_YAWN_THRESHOLD = 0.07;
const CLOSED_FRAMES_FOR_ALERT = 12;

let detector;
let animationId;
let stream;
let closedFrames = 0;
let yawnEvents = 0;
let lastYawnAt = 0;

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function computeEAR(keypoints, indices) {
  const [p1, p2, p3, p4, p5, p6] = indices.map((index) => keypoints[index]);
  const verticalA = distance(p2, p6);
  const verticalB = distance(p3, p5);
  const horizontal = distance(p1, p4);
  return (verticalA + verticalB) / (2 * horizontal);
}

function computeMouthRatio(keypoints) {
  const [left, top, right, bottom] = MOUTH.map((index) => keypoints[index]);
  const vertical = distance(top, bottom);
  const horizontal = distance(left, right);
  return vertical / horizontal;
}

function average(arr) {
  return arr.reduce((sum, value) => sum + value, 0) / arr.length;
}

function setInsights(items) {
  insightList.innerHTML = items.map((item) => `<li>${item}</li>`).join('');
}

function updateUi({ leftEAR, rightEAR, mouthRatio, score, status, insights }) {
  leftEarValue.textContent = leftEAR.toFixed(3);
  rightEarValue.textContent = rightEAR.toFixed(3);
  mouthValue.textContent = mouthRatio.toFixed(3);
  fatigueScore.textContent = Math.round(score).toString();
  fatigueBar.style.width = `${Math.min(score, 100)}%`;
  statusText.textContent = status;
  statusText.style.color = score >= 75 ? 'var(--danger)' : score >= 45 ? 'var(--warn)' : 'var(--success)';
  closedFramesValue.textContent = String(closedFrames);
  setInsights(insights);
}

function updateIdleUi(message) {
  statusText.textContent = message;
  fatigueScore.textContent = '0';
  fatigueBar.style.width = '0%';
  closedFramesValue.textContent = '0';
  leftEarValue.textContent = '--';
  rightEarValue.textContent = '--';
  mouthValue.textContent = '--';
}

function drawFace(keypoints) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = 'rgba(56, 189, 248, 0.9)';
  for (const point of keypoints) {
    ctx.beginPath();
    ctx.arc(canvas.width - point.x, point.y, 1.5, 0, Math.PI * 2);
    ctx.fill();
  }
}

function evaluateFatigue(leftEAR, rightEAR, mouthRatio) {
  const meanEAR = average([leftEAR, rightEAR]);
  const insights = [];
  let score = 10;
  let status = '清醒';

  if (meanEAR < EAR_CLOSED_THRESHOLD) {
    closedFrames += 1;
    insights.push('检测到双眼明显闭合，疑似瞌睡或长时间闭眼。');
    score += Math.min(55, closedFrames * 5);
  } else {
    if (closedFrames >= CLOSED_FRAMES_FOR_ALERT) {
      insights.push('刚刚出现一段持续闭眼行为，请提高注意力。');
    }
    closedFrames = 0;
  }

  if (meanEAR < EAR_DROWSY_THRESHOLD && meanEAR >= EAR_CLOSED_THRESHOLD) {
    score += 20;
    insights.push('眼睛开合偏小，可能存在轻度疲劳。');
  }

  if (mouthRatio > MOUTH_YAWN_THRESHOLD && Date.now() - lastYawnAt > 2500) {
    lastYawnAt = Date.now();
    yawnEvents += 1;
    insights.push('检测到疑似打哈欠行为。');
  }

  score += Math.min(30, yawnEvents * 6);

  if (closedFrames >= CLOSED_FRAMES_FOR_ALERT || score >= 75) {
    status = '高疲劳风险';
  } else if (score >= 45) {
    status = '需要关注';
  }

  if (!insights.length) {
    insights.push('眼睛与嘴部特征总体稳定，当前未见明显疲劳迹象。');
  }

  return { score: Math.min(score, 100), status, insights };
}

async function detectFrame() {
  if (!detector) return;

  const faces = await detector.estimateFaces(video, { flipHorizontal: false });
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (!faces.length) {
    updateIdleUi('未检测到人脸');
    setInsights(['请正对摄像头，并确认光线充足。']);
    animationId = requestAnimationFrame(detectFrame);
    return;
  }

  const keypoints = faces[0].keypoints;
  drawFace(keypoints);

  const leftEAR = computeEAR(keypoints, LEFT_EYE);
  const rightEAR = computeEAR(keypoints, RIGHT_EYE);
  const mouthRatio = computeMouthRatio(keypoints);
  const fatigue = evaluateFatigue(leftEAR, rightEAR, mouthRatio);
  updateUi({ leftEAR, rightEAR, mouthRatio, ...fatigue });

  animationId = requestAnimationFrame(detectFrame);
}

async function setupDetector() {
  await tf.setBackend('webgl');
  await tf.ready();

  detector = await faceLandmarksDetection.createDetector(
    faceLandmarksDetection.SupportedModels.MediaPipeFaceMesh,
    {
      runtime: 'mediapipe',
      refineLandmarks: true,
      solutionPath: 'https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh',
      maxFaces: 1,
    },
  );
}

async function startCamera() {
  startButton.disabled = true;
  startButton.textContent = '初始化中…';
  setInsights(['正在加载人脸关键点模型，请稍候。']);

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: 'user',
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });

    video.srcObject = stream;
    await video.play();
    videoPlaceholder.style.display = 'none';

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    await setupDetector();
    yawnEvents = 0;
    closedFrames = 0;
    updateIdleUi('分析中');
    setInsights(['模型已加载，正在持续分析面部特征。']);
    startButton.textContent = '分析运行中';

    if (animationId) {
      cancelAnimationFrame(animationId);
    }
    animationId = requestAnimationFrame(detectFrame);
  } catch (error) {
    console.error(error);
    startButton.disabled = false;
    startButton.textContent = '重新启动摄像头分析';
    updateIdleUi('启动失败');
    setInsights([
      '无法访问摄像头。请确认已授予浏览器摄像头权限。',
      `错误信息：${error.message}`,
    ]);
  }
}

startButton.addEventListener('click', startCamera);
