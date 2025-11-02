// Training functionality
function trainModel() {
    const btn = document.getElementById('trainBtn');
    const resultDiv = document.getElementById('trainingResult');
    const form = document.getElementById('trainingForm');
    const formData = new FormData(form);
    
    // Validate file
    if (!formData.get('training_file') || formData.get('training_file').size === 0) {
        resultDiv.innerHTML = `
            <div class="alert alert-error">
                <h3>❌ Error</h3>
                <p>Please select a training CSV file</p>
            </div>
        `;
        return;
    }
    
    btn.disabled = true;
    btn.textContent = 'Training...';
    resultDiv.innerHTML = '<div class="loading"><div class="spinner"></div><p>Uploading and training model, please wait...</p></div>';
    
    fetch('/patient/train', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            let html = `
                <div class="alert alert-success">
                    <h3>✅ Training Successful!</h3>
                    <p>Training Samples: ${data.samples}</p>
                    <p>Epochs Completed: ${data.epochs}</p>
                    <p>Training Accuracy: ${(data.accuracy * 100).toFixed(2)}%</p>
                    <p>Validation Accuracy: ${(data.val_accuracy * 100).toFixed(2)}%</p>`;
            
            if (data.auto_labeled) {
                html += `
                    <hr>
                    <h4>🤖 Auto-Labeling Used</h4>
                    <p><strong>Stages were automatically determined based on clinical thresholds:</strong></p>
                    <ul>
                        <li>Creatinine < 1.2 → Stage 1</li>
                        <li>Creatinine 1.2-2.0 → Stage 2</li>
                        <li>Creatinine 2.0-3.5 → Stage 3</li>
                        <li>Creatinine 3.5-5.0 → Stage 4</li>
                        <li>Creatinine > 5.0 → Stage 5</li>
                    </ul>`;
                
                if (data.stage_distribution) {
                    html += '<p><strong>Stage Distribution:</strong></p><ul>';
                    for (let stage in data.stage_distribution) {
                        html += `<li>${stage}: ${data.stage_distribution[stage]} patients</li>`;
                    }
                    html += '</ul>';
                }
            }
            
            html += '</div>';
            resultDiv.innerHTML = html;
        } else {
            resultDiv.innerHTML = `
                <div class="alert alert-error">
                    <h3>❌ Training Failed</h3>
                    <p>${data.error}</p>
                </div>
            `;
        }
        btn.disabled = false;
        btn.textContent = '🚀 Start Training';
    })
    .catch(error => {
        resultDiv.innerHTML = `
            <div class="alert alert-error">
                <h3>❌ Error</h3>
                <p>${error.message}</p>
            </div>
        `;
        btn.disabled = false;
        btn.textContent = '🚀 Start Training';
    });
}

// Prediction functionality
function predictManual() {
    const form = document.getElementById('predictionForm');
    const resultDiv = document.getElementById('predictionResult');
    const formData = new FormData(form);
    
    resultDiv.innerHTML = '<div class="loading"><div class="spinner"></div><p>Making prediction...</p></div>';
    
    fetch('/patient/predict', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            displayPrediction(data);
        } else {
            resultDiv.innerHTML = `
                <div class="alert alert-error">
                    <h3>❌ Prediction Failed</h3>
                    <p>${data.error}</p>
                </div>
            `;
        }
    })
    .catch(error => {
        resultDiv.innerHTML = `
            <div class="alert alert-error">
                <h3>❌ Error</h3>
                <p>${error.message}</p>
            </div>
        `;
    });
}

function displayPrediction(data) {
    const resultDiv = document.getElementById('predictionResult');
    
    let html = `
        <div class="prediction-result">
            <h2>🏥 CKD Risk Assessment Results</h2>
            <div class="stage-display" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; border-radius: 10px; margin: 20px 0;">
                <h1 style="margin: 0;">Predicted: ${data.stage}</h1>
                <p style="font-size: 1.5rem; margin: 10px 0;">Confidence: ${(data.confidence * 100).toFixed(1)}%</p>
            </div>
        </div>
    `;
    
    // Display recommendations first if available
    if (data.recommendations && data.recommendations.length > 0) {
        html += `
            <div class="card">
                <h3>📋 AI Analysis & Recommendations</h3>
                <div style="line-height: 1.8;">
        `;
        
        data.recommendations.forEach(rec => {
            // Check if it's a heading or regular text
            if (rec.includes('**')) {
                // Parse markdown-style bold text
                rec = rec.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
                html += `<p>${rec}</p>`;
            } else if (rec === '') {
                html += '<br>';
            } else {
                html += `<p>${rec}</p>`;
            }
        });
        
        html += `
                </div>
            </div>
        `;
    }
    
    // Display SHAP analysis with better visualization
    if (data.importances && data.importances.length > 0) {
        html += `
            <div class="card">
                <h3>🔬 Technical Analysis (SHAP Feature Impact)</h3>
                <p>How each factor contributed to the prediction:</p>
                <div class="feature-importance">
        `;
        
        data.importances.forEach((feat, idx) => {
            const width = Math.min(Math.abs(feat.importance) * 500, 100); // Scale for better visualization
            const color = feat.importance > 0 ? '#e74c3c' : '#27ae60'; // Red for risk, green for protective
            const direction = feat.importance > 0 ? 'Risk Factor' : 'Protective';
            
            html += `
                <div style="margin: 10px 0; padding: 10px; background: #f8f9fa; border-radius: 5px;">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <span><strong>${feat.feature}</strong>: ${feat.value}</span>
                        <span style="color: ${color}; font-weight: bold;">${direction}</span>
                    </div>
                    <div style="background: #e0e0e0; height: 20px; border-radius: 10px; margin-top: 5px; overflow: hidden;">
                        <div style="width: ${width}%; background: ${color}; height: 100%; transition: width 0.3s;"></div>
                    </div>
                    <small>Impact Score: ${(Math.abs(feat.importance) * 100).toFixed(2)}%</small>
                </div>
            `;
        });
        
        html += `
                </div>
            </div>
        `;
    }
    
    resultDiv.innerHTML = html;
}

// Load test data into form
function loadTestData(index) {
    const testData = window.testDataset[index];
    
    for (let key in testData) {
        if (key !== 'ckd_stage') {
            const element = document.getElementById(key);
            if (element) {
                element.value = testData[key];
            }
        }
    }
    
    // Show actual stage
    const actualStage = testData.ckd_stage;
    document.getElementById('actualStage').innerHTML = `
        <div class="alert alert-info">
            <strong>Actual CKD Stage:</strong> ${actualStage}
        </div>
    `;
}

// Switch between input methods
function showManualInput() {
    document.getElementById('manualInput').style.display = 'block';
    document.getElementById('testDataInput').style.display = 'none';
}

function showTestData() {
    document.getElementById('manualInput').style.display = 'none';
    document.getElementById('testDataInput').style.display = 'block';
}

// CSV file prediction
function predictCSV() {
    const form = document.getElementById('testFileForm');
    const resultDiv = document.getElementById('predictionResult');
    const formData = new FormData(form);
    
    resultDiv.innerHTML = '<div class="loading"><div class="spinner"></div><p>Processing CSV file...</p></div>';
    
    fetch('/patient/predict', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        if (data.success && data.batch) {
            displayBatchResults(data);
        } else {
            resultDiv.innerHTML = `
                <div class="alert alert-error">
                    <h3>❌ Prediction Failed</h3>
                    <p>${data.error || 'Unknown error'}</p>
                </div>
            `;
        }
    })
    .catch(error => {
        resultDiv.innerHTML = `
            <div class="alert alert-error">
                <h3>❌ Error</h3>
                <p>${error.message}</p>
            </div>
        `;
    });
}

function displayBatchResults(data) {
    const resultDiv = document.getElementById('predictionResult');
    
    let html = '<div class="batch-results">';
    
    // Summary card
    html += `
        <div class="card">
            <h2>📊 Batch Prediction Results</h2>
            <p>Total Patients Analyzed: ${data.total_patients || data.results.length}</p>
    `;
    
    if (data.accuracy !== null) {
        html += `
            <div class="alert alert-success">
                <strong>Overall Accuracy:</strong> ${(data.accuracy * 100).toFixed(1)}%
            </div>
        `;
    }
    
    html += '</div>';
    
    // Results for each patient
    data.results.forEach((result, index) => {
        const bgColor = index % 2 === 0 ? '#f8f9fa' : '#ffffff';
        
        html += `
            <div class="card" style="background: ${bgColor}; margin: 15px 0;">
                <div style="border-left: 4px solid #667eea; padding-left: 15px;">
                    <h3>Patient #${result.row}</h3>
                    <div style="display: flex; gap: 20px; flex-wrap: wrap; margin: 15px 0;">
                        <div>
                            <strong>Predicted Stage:</strong> 
                            <span style="background: #667eea; color: white; padding: 5px 10px; border-radius: 5px;">${result.stage}</span>
                        </div>
                        <div>
                            <strong>Confidence:</strong> 
                            <span style="font-weight: bold; color: #27ae60;">${(result.confidence * 100).toFixed(1)}%</span>
                        </div>
        `;
        
        if (result.actual) {
            const statusColor = result.correct ? '#27ae60' : '#e74c3c';
            html += `
                        <div>
                            <strong>Actual Stage:</strong> ${result.actual}
                        </div>
                        <div>
                            <strong>Prediction:</strong> 
                            <span style="color: ${statusColor};">${result.correct ? '✅ Correct' : '❌ Incorrect'}</span>
                        </div>
            `;
        }
        
        html += `
                    </div>
        `;
        
        // Display top features if available
        if (result.top_features && result.top_features.length > 0) {
            html += `
                    <div style="margin-top: 15px;">
                        <strong>🔍 Key Factors:</strong>
                        <div style="display: flex; gap: 10px; flex-wrap: wrap; margin-top: 10px;">
            `;
            
            result.top_features.slice(0, 3).forEach(feat => {
                const color = feat.importance > 0 ? '#e74c3c' : '#27ae60';
                html += `
                            <span style="background: ${color}20; color: ${color}; padding: 5px 10px; border-radius: 5px; border: 1px solid ${color};">
                                ${feat.feature}: ${feat.value} (${(Math.abs(feat.importance) * 100).toFixed(1)}%)
                            </span>
                `;
            });
            
            html += `
                        </div>
                    </div>
            `;
        }
        
        // Display recommendations if available
        if (result.recommendations && result.recommendations.length > 0) {
            html += `
                    <details style="margin-top: 15px;">
                        <summary style="cursor: pointer; font-weight: bold; color: #667eea;">📋 View Recommendations & Analysis</summary>
                        <div style="margin-top: 10px; padding: 15px; background: white; border-radius: 5px;">
            `;
            
            result.recommendations.forEach(rec => {
                // Parse markdown-style bold text
                if (rec.includes('**')) {
                    rec = rec.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
                    html += `<p style="margin: 5px 0;">${rec}</p>`;
                } else if (rec === '') {
                    html += '<br>';
                } else {
                    html += `<p style="margin: 5px 0;">${rec}</p>`;
                }
            });
            
            html += `
                        </div>
                    </details>
            `;
        }
        
        html += `
                </div>
            </div>
        `;
    });
    
    html += '</div>';
    
    resultDiv.innerHTML = html;
}

// Form validation
function validateForm() {
    const form = document.getElementById('predictionForm');
    const inputs = form.querySelectorAll('input[required], select[required]');
    
    for (let input of inputs) {
        if (!input.value) {
            alert(`Please fill in: ${input.previousElementSibling.textContent}`);
            input.focus();
            return false;
        }
    }
    return true;
}
