import React, { useState, useRef, useEffect } from 'react';

export default function DashcamDetector() {
  const [videoFile, setVideoFile] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [detections, setDetections] = useState([]);
  const [allPotholesEverFound, setAllPotholesEverFound] = useState([]); // PERSISTENT LIST
  const [currentFrame, setCurrentFrame] = useState(0);
  const [totalFrames, setTotalFrames] = useState(0);
  const [fps, setFps] = useState(0);
  const [usingCustomModel, setUsingCustomModel] = useState(false);
  const [error, setError] = useState('');
  const [logs, setLogs] = useState([]);
  const canvasRef = useRef(null);
  const wsRef = useRef(null);

  const addLog = (msg) => {
    setLogs(prev => [...prev.slice(-5), `${new Date().toLocaleTimeString()}: ${msg}`]);
  };

  useEffect(() => {
    fetch('http://localhost:8000/model-info')
      .then(res => res.json())
      .then(data => {
        setUsingCustomModel(data.using_custom_model);
        addLog(`Model loaded: ${data.using_custom_model ? 'Custom AI' : 'Basic CV'}`);
      })
      .catch(err => {
        setError('Cannot connect to server. Is it running on port 8000?');
        addLog('ERROR: Server not responding');
      });

    return () => {
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, []);

  const handleFileSelect = (e) => {
    const file = e.target.files[0];
    if (file && file.type.startsWith('video/')) {
      setVideoFile(file);
      setDetections([]);
      setAllPotholesEverFound([]); // Clear permanent list on new video
      setCurrentFrame(0);
      setTotalFrames(0);
      setError('');
      addLog(`Video selected: ${file.name}`);
    }
  };

  const startProcessing = async () => {
    if (!videoFile) return;

    setIsProcessing(true);
    setError('');
    addLog('Uploading video...');
    
    const formData = new FormData();
    formData.append('video', videoFile);

    try {
      const response = await fetch('http://localhost:8000/upload', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error('Upload failed');
      }

      addLog('Video uploaded, connecting WebSocket...');

      const ws = new WebSocket('ws://localhost:8000/ws');
      wsRef.current = ws;

      ws.onopen = () => {
        addLog('WebSocket connected, processing started!');
      };

      ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        
        if (data.type === 'frame') {
          setCurrentFrame(data.frame_number);
          setTotalFrames(data.total_frames);
          setFps(data.fps);
          setUsingCustomModel(data.using_custom_model);
          
          const canvas = canvasRef.current;
          const ctx = canvas.getContext('2d');
          const img = new Image();
          img.onload = () => {
            canvas.width = img.width;
            canvas.height = img.height;
            ctx.drawImage(img, 0, 0);
          };
          img.src = 'data:image/jpeg;base64,' + data.frame;
          
          // Current frame detections (for bounding boxes)
          setDetections(data.detections);
          
          // PERMANENT LIST - ADD ALL POTHOLES FOUND, NEVER REMOVE
          const potholes = data.detections.filter(d => d.type.toLowerCase().includes('pothole'));
          
          if (potholes.length > 0) {
             setAllPotholesEverFound(prev => {
                const newPotholes = potholes.map(p => ({
                  id: `${data.frame_number}-${p.x}-${p.y}-${Date.now()}`, // Unique ID
                  type: p.type,
                  confidence: p.confidence,
                  accuracy: (p.confidence * 100).toFixed(1), // Add accuracy percentage
                  x: p.x,
                  y: p.y,
                  width: p.width,
                  height: p.height,
                  frame: data.frame_number,
                  timestamp: new Date().toLocaleTimeString(),
                  pothole_id: p.pothole_id || 'unknown'
                }));
                // Combine existing detections with new ones
                return [...prev, ...newPotholes];
             });
            addLog(`Found ${potholes.length} pothole(s) in frame ${data.frame_number}`);
          }
          
          if (data.frame_number % 30 === 0) {
            addLog(`Frame ${data.frame_number}/${data.total_frames}`);
          }
        } else if (data.type === 'complete') {
          setIsProcessing(false);
          ws.close();
          const total = allPotholesEverFound.length;
          addLog(`Complete! ${total} potholes found in ${data.total_frames} frames`);
          alert(`✅ Processing Complete!\n\n🕳️ Total Potholes: ${total}\n📹 Frames: ${data.total_frames}\n⚡ Speed: ${data.average_fps.toFixed(1)} FPS`);
        } else if (data.type === 'error') {
          setIsProcessing(false);
          setError('Processing error: ' + data.message);
          addLog('ERROR: ' + data.message);
          ws.close();
        }
      };

      ws.onerror = (err) => {
        setIsProcessing(false);
        setError('WebSocket error. Check server logs.');
        addLog('ERROR: WebSocket connection failed');
      };

      ws.onclose = () => {
        addLog('WebSocket closed');
      };

    } catch (error) {
      console.error('Processing error:', error);
      setIsProcessing(false);
      setError('Error: ' + error.message);
      addLog('ERROR: ' + error.message);
    }
  };

  const stopProcessing = () => {
    if (wsRef.current) {
      wsRef.current.close();
    }
    setIsProcessing(false);
    addLog('Processing stopped by user');
  };

  const progress = totalFrames > 0 ? (currentFrame / totalFrames) * 100 : 0;

  return (
    <div style={styles.container}>
      <div style={styles.content}>
        <h1 style={styles.title}>🚗 Dashcam Pothole Detector</h1>
        
        {error && (
          <div style={styles.errorBox}>
            ⚠️ {error}
          </div>
        )}

        <div style={styles.statusBox}>
          <strong>Model Status:</strong> {usingCustomModel ? '✅ Custom AI Model' : '⚠️ Basic Detection'}
        </div>

        <div style={styles.grid}>
          {/* Controls */}
          <div style={styles.panel}>
            <h2 style={styles.panelTitle}>Controls</h2>
            
            <input
              type="file"
              accept="video/*"
              onChange={handleFileSelect}
              disabled={isProcessing}
              style={styles.fileInput}
            />

            {videoFile && (
              <div style={styles.fileInfo}>
                📹 {videoFile.name} ({(videoFile.size / 1024 / 1024).toFixed(2)} MB)
              </div>
            )}

            <button
              onClick={isProcessing ? stopProcessing : startProcessing}
              disabled={!videoFile}
              style={{
                ...styles.button,
                ...(videoFile ? styles.buttonActive : styles.buttonDisabled)
              }}
            >
              {isProcessing ? '⏸️ Stop' : '▶️ Start Detection'}
            </button>

            {isProcessing && (
              <div style={styles.progressContainer}>
                <div style={styles.progressLabel}>
                  Progress: {progress.toFixed(1)}%
                </div>
                <div style={styles.progressBar}>
                  <div style={{...styles.progressFill, width: `${progress}%`}}></div>
                </div>
              </div>
            )}

            <div style={styles.statsGrid}>
              <div style={styles.stat}>
                <div style={styles.statLabel}>Frames</div>
                <div style={styles.statValue}>{currentFrame} / {totalFrames || '?'}</div>
              </div>
              <div style={styles.stat}>
                <div style={styles.statLabel}>Speed</div>
                <div style={styles.statValue}>{fps.toFixed(1)} FPS</div>
              </div>
              <div style={styles.stat}>
                <div style={styles.statLabel}>Current Frame</div>
                <div style={styles.statValue}>{detections.length}</div>
              </div>
              <div style={{...styles.stat, gridColumn: 'span 3', background: '#991b1b'}}>
                <div style={styles.statLabel}>🕳️ TOTAL POTHOLES FOUND</div>
                {/* MODIFIED: Counter uses persistent list length */}
                <div style={{...styles.statValue, fontSize: '2em', color: '#fca5a5'}}>
                    {allPotholesEverFound.length}
                </div>
              </div>
            </div>

            <div style={styles.logsPanel}>
              <strong>Activity Log:</strong>
              {logs.map((log, i) => (
                <div key={i} style={styles.logEntry}>{log}</div>
              ))}
            </div>
          </div>

          {/* Video Display */}
          <div style={styles.videoPanel}>
            <h2 style={styles.panelTitle}>Live Detection Feed</h2>
            <div style={styles.canvasContainer}>
              {videoFile ? (
                <canvas ref={canvasRef} style={styles.canvas} />
              ) : (
                <div style={styles.placeholder}>
                  📤 Upload a dashcam video to begin
                </div>
              )}
            </div>

            <div style={styles.detectionsPanel}>
              <h3 style={styles.panelTitle}>
                Pothole Detection History ({allPotholesEverFound.length})
              </h3>
              {/* MODIFIED: Show persistent list instead of current detections */}
              {allPotholesEverFound.length > 0 ? (
                <div style={styles.detectionsList}>
                  {allPotholesEverFound.slice().reverse().map((det, idx) => (
                    <div key={det.id} style={{
                      ...styles.detection,
                      borderLeft: '4px solid #ef4444'
                    }}>
                      <div>
                        <strong>POTHOLE DETECTED</strong>
                        <div style={styles.detectionDetails}>
                          Frame: {det.frame} | Position: ({det.x}, {det.y})
                        </div>
                      </div>
                      <div style={styles.confidence}>
                        {det.accuracy}%
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div style={styles.noDetections}>
                  {isProcessing ? 'Analyzing...' : 'No detections yet'}
                </div>
              )}
            </div>
          </div>
        </div>

        <div style={styles.instructions}>
          <strong>📋 Quick Start:</strong>
          <ol style={styles.instructionsList}>
            <li>Make sure server is running: <code>python server.py</code></li>
            <li>Upload a dashcam video file</li>
            <li>Click "Start Detection"</li>
            <li>Watch real-time detection results!</li>
          </ol>
        </div>
      </div>
    </div>
  );
}

const styles = {
  container: {
    minHeight: '100vh',
    background: 'linear-gradient(135deg, #1a1a2e 0%, #16213e 100%)',
    color: '#fff',
    padding: '20px',
    fontFamily: 'Arial, sans-serif'
  },
  content: {
    maxWidth: '1400px',
    margin: '0 auto'
  },
  title: {
    textAlign: 'center',
    fontSize: '2.5em',
    marginBottom: '20px',
    background: 'linear-gradient(to right, #60a5fa, #a78bfa)',
    WebkitBackgroundClip: 'text',
    WebkitTextFillColor: 'transparent',
    backgroundClip: 'text'
  },
  errorBox: {
    background: '#991b1b',
    border: '2px solid #dc2626',
    padding: '15px',
    borderRadius: '8px',
    marginBottom: '20px'
  },
  statusBox: {
    background: '#1e293b',
    border: '1px solid #334155',
    padding: '15px',
    borderRadius: '8px',
    marginBottom: '20px',
    textAlign: 'center'
  },
  grid: {
    display: 'grid',
    gridTemplateColumns: '350px 1fr',
    gap: '20px',
    marginBottom: '20px'
  },
  panel: {
    background: '#1e293b',
    border: '1px solid #334155',
    borderRadius: '8px',
    padding: '20px'
  },
  panelTitle: {
    fontSize: '1.3em',
    marginBottom: '15px',
    borderBottom: '2px solid #334155',
    paddingBottom: '10px'
  },
  fileInput: {
    width: '100%',
    padding: '10px',
    marginBottom: '15px',
    background: '#0f172a',
    border: '1px solid #334155',
    borderRadius: '4px',
    color: '#fff',
    cursor: 'pointer'
  },
  fileInfo: {
    background: '#334155',
    padding: '10px',
    borderRadius: '4px',
    marginBottom: '15px',
    fontSize: '0.9em'
  },
  button: {
    width: '100%',
    padding: '15px',
    fontSize: '1.1em',
    borderRadius: '8px',
    border: 'none',
    cursor: 'pointer',
    fontWeight: 'bold',
    marginBottom: '15px'
  },
  buttonActive: {
    background: 'linear-gradient(to right, #2563eb, #7c3aed)',
    color: '#fff'
  },
  buttonDisabled: {
    background: '#475569',
    color: '#94a3b8',
    cursor: 'not-allowed'
  },
  progressContainer: {
    marginBottom: '15px'
  },
  progressLabel: {
    marginBottom: '5px',
    fontSize: '0.9em'
  },
  progressBar: {
    width: '100%',
    height: '8px',
    background: '#334155',
    borderRadius: '4px',
    overflow: 'hidden'
  },
  progressFill: {
    height: '100%',
    background: 'linear-gradient(to right, #3b82f6, #8b5cf6)',
    transition: 'width 0.3s'
  },
  statsGrid: {
    display: 'grid',
    gridTemplateColumns: '1fr 1fr 1fr',
    gap: '10px',
    marginBottom: '15px'
  },
  stat: {
    background: '#334155',
    padding: '10px',
    borderRadius: '4px',
    textAlign: 'center'
  },
  statLabel: {
    fontSize: '0.75em',
    color: '#94a3b8',
    marginBottom: '5px'
  },
  statValue: {
    fontSize: '1.5em',
    fontWeight: 'bold'
  },
  logsPanel: {
    background: '#0f172a',
    padding: '10px',
    borderRadius: '4px',
    fontSize: '0.85em',
    maxHeight: '150px',
    overflowY: 'auto'
  },
  logEntry: {
    padding: '5px 0',
    borderBottom: '1px solid #1e293b',
    color: '#94a3b8'
  },
  videoPanel: {
    background: '#1e293b',
    border: '1px solid #334155',
    borderRadius: '8px',
    padding: '20px'
  },
  canvasContainer: {
    background: '#000',
    borderRadius: '8px',
    marginBottom: '20px',
    minHeight: '400px',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center'
  },
  canvas: {
    maxWidth: '100%',
    height: 'auto',
    borderRadius: '8px'
  },
  placeholder: {
    color: '#64748b',
    textAlign: 'center',
    fontSize: '1.2em'
  },
  detectionsPanel: {
    background: '#0f172a',
    padding: '15px',
    borderRadius: '8px'
  },
  detectionsList: {
    maxHeight: '300px',
    overflowY: 'auto'
  },
  detection: {
    background: '#1e293b',
    padding: '10px',
    marginBottom: '10px',
    borderRadius: '4px',
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center'
  },
  detectionDetails: {
    fontSize: '0.85em',
    color: '#94a3b8',
    marginTop: '5px'
  },
  confidence: {
    fontSize: '1.2em',
    fontWeight: 'bold',
    color: '#60a5fa'
  },
  noDetections: {
    textAlign: 'center',
    color: '#64748b',
    padding: '20px'
  },
  instructions: {
    background: '#1e3a8a',
    border: '1px solid #2563eb',
    padding: '20px',
    borderRadius: '8px'
  },
  instructionsList: {
    marginTop: '10px',
    paddingLeft: '20px'
  }
};