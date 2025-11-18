// Chat Interface JavaScript

// State management
const state = {
    history: [],
    currentText: '',
    isAnalyzing: false,
    stats: {
        positive: 0,
        negative: 0,
        total: 0
    }
};

// DOM elements
const elements = {
    messagesContainer: document.querySelector('.messages-container'),
    inputField: document.querySelector('.input-field'),
    sendBtn: document.querySelector('.send-btn'),
    charCounter: document.querySelector('.char-counter'),
    loadingIndicator: document.querySelector('.loading-indicator'),
    historyList: document.querySelector('.history-list'),
    statsPositive: document.querySelector('.stats-positive'),
    statsNegative: document.querySelector('.stats-negative'),
    welcomeMessage: document.querySelector('.welcome-message'),
    newChatBtn: document.querySelector('.new-chat-btn')
};

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    setupEventListeners();
    loadHistory();
    checkModelHealth();
});

// Setup event listeners
function setupEventListeners() {
    // Send button click
    elements.sendBtn?.addEventListener('click', handleSend);
    
    // Enter key to send (Shift+Enter for new line)
    elements.inputField?.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            handleSend();
        }
    });
    
    // Character counter
    elements.inputField?.addEventListener('input', updateCharCounter);
    
    // Example prompts
    document.querySelectorAll('.example-card').forEach(card => {
        card.addEventListener('click', () => {
            const text = card.querySelector('.example-text').textContent;
            elements.inputField.value = text;
            updateCharCounter();
            elements.inputField.focus();
        });
    });
    
    // New chat button
    elements.newChatBtn?.addEventListener('click', startNewChat);
    
    // Auto-resize textarea
    elements.inputField?.addEventListener('input', autoResizeTextarea);
}

// Auto-resize textarea
function autoResizeTextarea() {
    const textarea = elements.inputField;
    textarea.style.height = 'auto';
    textarea.style.height = Math.min(textarea.scrollHeight, 150) + 'px';
}

// Update character counter
function updateCharCounter() {
    const length = elements.inputField.value.length;
    const maxLength = 500;
    
    if (elements.charCounter) {
        elements.charCounter.textContent = `${length}/${maxLength}`;
        
        if (length > maxLength * 0.9) {
            elements.charCounter.classList.add('warning');
        } else {
            elements.charCounter.classList.remove('warning');
        }
    }
}

// Handle send message
async function handleSend() {
    const text = elements.inputField.value.trim();
    
    if (!text || state.isAnalyzing) return;
    
    // Clear input
    elements.inputField.value = '';
    updateCharCounter();
    elements.inputField.style.height = 'auto';
    
    // Hide welcome message
    if (elements.welcomeMessage) {
        elements.welcomeMessage.style.display = 'none';
    }
    
    // Add user message
    addMessage('user', text);
    
    // Show loading
    showLoading(true);
    state.isAnalyzing = true;
    elements.sendBtn.disabled = true;
    
    try {
        // Call API
        const result = await analyzeSentiment(text);
        
        // Hide loading
        showLoading(false);
        
        // Add assistant response
        addMessage('assistant', text, result);
        
        // Update stats
        updateStats(result.sentiment);
        
        // Save to history
        saveToHistory(text, result);
        
    } catch (error) {
        console.error('Error analyzing sentiment:', error);
        showLoading(false);
        addErrorMessage('Failed to analyze sentiment. Please try again.');
    } finally {
        state.isAnalyzing = false;
        elements.sendBtn.disabled = false;
        elements.inputField.focus();
    }
}

// Call sentiment analysis API
async function analyzeSentiment(text) {
    const response = await fetch('/api/predict', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({ text })
    });
    
    if (!response.ok) {
        throw new Error('API request failed');
    }
    
    return await response.json();
}

// Check model health
async function checkModelHealth() {
    try {
        const response = await fetch('/api/health');
        const data = await response.json();
        
        const statusDot = document.querySelector('.status-dot');
        const statusText = document.querySelector('.status-text');
        
        if (data.status === 'healthy') {
            if (statusDot) statusDot.style.background = 'var(--positive)';
            if (statusText) statusText.textContent = 'Model Ready';
        } else {
            if (statusDot) statusDot.style.background = 'var(--negative)';
            if (statusText) statusText.textContent = 'Model Error';
        }
    } catch (error) {
        console.error('Health check failed:', error);
    }
}

// Add message to chat
function addMessage(role, text, result = null) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message message-${role}`;
    
    const time = new Date().toLocaleTimeString('en-US', { 
        hour: '2-digit', 
        minute: '2-digit' 
    });
    
    if (role === 'user') {
        messageDiv.innerHTML = `
            <div class="message-content">
                <div class="message-text">${escapeHtml(text)}</div>
                <div class="message-metadata">
                    <span>${time}</span>
                </div>
            </div>
        `;
    } else {
        const sentimentClass = result.sentiment.toLowerCase();
        const sentimentIcon = result.sentiment === 'Positive' ? '😊' : 
                            result.sentiment === 'Negative' ? '😞' : '😐';
        const confidencePercent = (result.confidence * 100).toFixed(1);
        
        messageDiv.innerHTML = `
            <div class="message-content">
                <div class="message-text">${escapeHtml(text)}</div>
                <div class="sentiment-result">
                    <div class="sentiment-label ${sentimentClass}">
                        <span>${sentimentIcon}</span>
                        <span>Sentiment: ${result.sentiment}</span>
                    </div>
                    <div class="confidence-bar-container">
                        <div class="confidence-label">
                            <span>Confidence</span>
                            <span>${confidencePercent}%</span>
                        </div>
                        <div class="confidence-bar">
                            <div class="confidence-fill ${sentimentClass}" 
                                 style="width: 0%" 
                                 data-width="${confidencePercent}%"></div>
                        </div>
                    </div>
                </div>
                <div class="message-metadata">
                    <span>${time}</span>
                </div>
            </div>
        `;
    }
    
    elements.messagesContainer.appendChild(messageDiv);
    
    // Animate confidence bar
    if (result) {
        setTimeout(() => {
            const confidenceFill = messageDiv.querySelector('.confidence-fill');
            if (confidenceFill) {
                confidenceFill.style.width = confidenceFill.getAttribute('data-width');
            }
        }, 100);
    }
    
    // Scroll to bottom
    scrollToBottom();
}

// Add error message
function addErrorMessage(errorText) {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message message-assistant';
    
    messageDiv.innerHTML = `
        <div class="message-content" style="background: rgba(239, 68, 68, 0.1); border-color: var(--negative);">
            <div class="message-text" style="color: var(--negative);">
                ⚠️ ${escapeHtml(errorText)}
            </div>
        </div>
    `;
    
    elements.messagesContainer.appendChild(messageDiv);
    scrollToBottom();
}

// Show/hide loading indicator
function showLoading(show) {
    if (elements.loadingIndicator) {
        if (show) {
            elements.loadingIndicator.classList.add('active');
        } else {
            elements.loadingIndicator.classList.remove('active');
        }
        scrollToBottom();
    }
}

// Scroll to bottom of messages
function scrollToBottom() {
    if (elements.messagesContainer) {
        elements.messagesContainer.scrollTop = elements.messagesContainer.scrollHeight;
    }
}

// Update statistics
function updateStats(sentiment) {
    state.stats.total++;
    
    if (sentiment === 'Positive') {
        state.stats.positive++;
    } else if (sentiment === 'Negative') {
        state.stats.negative++;
    }
    
    // Update UI
    if (elements.statsPositive) {
        elements.statsPositive.textContent = state.stats.positive;
    }
    if (elements.statsNegative) {
        elements.statsNegative.textContent = state.stats.negative;
    }
    
    // Save to localStorage
    localStorage.setItem('sentimentStats', JSON.stringify(state.stats));
}

// Save to history
function saveToHistory(text, result) {
    const historyItem = {
        id: Date.now(),
        text: text.substring(0, 50) + (text.length > 50 ? '...' : ''),
        sentiment: result.sentiment,
        confidence: result.confidence,
        timestamp: new Date().toISOString()
    };
    
    state.history.unshift(historyItem);
    
    // Keep only last 20 items
    if (state.history.length > 20) {
        state.history = state.history.slice(0, 20);
    }
    
    // Save to localStorage
    localStorage.setItem('sentimentHistory', JSON.stringify(state.history));
    
    // Update UI
    updateHistoryUI();
}

// Load history from localStorage
function loadHistory() {
    const savedHistory = localStorage.getItem('sentimentHistory');
    const savedStats = localStorage.getItem('sentimentStats');
    
    if (savedHistory) {
        state.history = JSON.parse(savedHistory);
        updateHistoryUI();
    }
    
    if (savedStats) {
        state.stats = JSON.parse(savedStats);
        if (elements.statsPositive) {
            elements.statsPositive.textContent = state.stats.positive;
        }
        if (elements.statsNegative) {
            elements.statsNegative.textContent = state.stats.negative;
        }
    }
}

// Update history UI
function updateHistoryUI() {
    if (!elements.historyList) return;
    
    elements.historyList.innerHTML = '';
    
    if (state.history.length === 0) {
        elements.historyList.innerHTML = `
            <div class="empty-state">
                <div class="empty-state-icon">💬</div>
                <div class="empty-state-text">No history yet</div>
            </div>
        `;
        return;
    }
    
    state.history.forEach(item => {
        const historyItemDiv = document.createElement('div');
        historyItemDiv.className = 'history-item';
        
        const sentimentClass = item.sentiment.toLowerCase();
        
        historyItemDiv.innerHTML = `
            <div class="history-text">${escapeHtml(item.text)}</div>
            <div class="history-sentiment sentiment-${sentimentClass}">
                ${item.sentiment} (${(item.confidence * 100).toFixed(0)}%)
            </div>
        `;
        
        historyItemDiv.addEventListener('click', () => {
            elements.inputField.value = item.text;
            updateCharCounter();
            elements.inputField.focus();
        });
        
        elements.historyList.appendChild(historyItemDiv);
    });
}

// Start new chat
function startNewChat() {
    // Clear messages (keep welcome message)
    const messages = elements.messagesContainer.querySelectorAll('.message');
    messages.forEach(msg => msg.remove());
    
    if (elements.welcomeMessage) {
        elements.welcomeMessage.style.display = 'block';
    }
    
    // Clear loading
    showLoading(false);
    
    // Focus input
    elements.inputField.focus();
}

// Utility: Escape HTML
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Sidebar toggle for mobile
const sidebarToggle = document.querySelector('.sidebar-toggle');
const sidebar = document.querySelector('.sidebar');
const sidebarOverlay = document.querySelector('.sidebar-overlay');

if (sidebarToggle) {
    sidebarToggle.addEventListener('click', () => {
        sidebar?.classList.toggle('open');
        sidebarOverlay?.classList.toggle('active');
    });
}

if (sidebarOverlay) {
    sidebarOverlay.addEventListener('click', () => {
        sidebar?.classList.remove('open');
        sidebarOverlay?.classList.remove('active');
    });
}

// Export functions for testing
if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        analyzeSentiment,
        addMessage,
        updateStats,
        escapeHtml
    };
}
