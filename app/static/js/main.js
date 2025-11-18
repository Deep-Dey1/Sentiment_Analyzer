// Main JavaScript for Landing Page

// Smooth scroll for navigation links
document.querySelectorAll('.nav-link').forEach(link => {
    link.addEventListener('click', (e) => {
        const href = link.getAttribute('href');
        if (href.startsWith('#')) {
            e.preventDefault();
            const target = document.querySelector(href);
            if (target) {
                target.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
        }
    });
});

// Animated typing effect for demo text
function typeWriter(element, text, speed = 50) {
    let i = 0;
    element.textContent = '';
    
    function type() {
        if (i < text.length) {
            element.textContent += text.charAt(i);
            i++;
            setTimeout(type, speed);
        }
    }
    
    type();
}

// Initialize demo preview with typing animation
const demoText = document.querySelector('.demo-text');
if (demoText) {
    const text = demoText.textContent;
    setTimeout(() => {
        typeWriter(demoText, text, 30);
    }, 1000);
}

// Animate demo result on scroll
const demoResult = document.querySelector('.demo-result');
if (demoResult) {
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const confidenceFill = entry.target.querySelector('.result-fill');
                if (confidenceFill) {
                    const width = confidenceFill.getAttribute('data-width') || '95%';
                    confidenceFill.style.width = width;
                }
            }
        });
    }, { threshold: 0.5 });
    
    observer.observe(demoResult);
}

// Animate stats on scroll
const statValues = document.querySelectorAll('.stat-value');
function animateValue(element, start, end, duration) {
    let startTimestamp = null;
    const step = (timestamp) => {
        if (!startTimestamp) startTimestamp = timestamp;
        const progress = Math.min((timestamp - startTimestamp) / duration, 1);
        const value = Math.floor(progress * (end - start) + start);
        
        if (element.textContent.includes('%')) {
            element.textContent = value + '%';
        } else if (element.textContent.includes('s')) {
            element.textContent = '<' + (value / 10).toFixed(1) + 's';
        } else {
            element.textContent = value.toLocaleString() + '+';
        }
        
        if (progress < 1) {
            window.requestAnimationFrame(step);
        }
    };
    window.requestAnimationFrame(step);
}

// Observe stats section
const statsSection = document.querySelector('.stats');
if (statsSection) {
    const statsObserver = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                statValues.forEach(stat => {
                    const text = stat.textContent;
                    let targetValue = 0;
                    
                    if (text.includes('%')) {
                        targetValue = parseInt(text);
                        animateValue(stat, 0, targetValue, 2000);
                    } else if (text.includes('s')) {
                        targetValue = 10; // represents 1.0s
                        animateValue(stat, 0, targetValue, 2000);
                    } else {
                        targetValue = 25000;
                        animateValue(stat, 0, targetValue, 2000);
                    }
                });
                statsObserver.disconnect();
            }
        });
    }, { threshold: 0.5 });
    
    statsObserver.observe(statsSection);
}

// Feature cards hover animation
const featureCards = document.querySelectorAll('.feature-card');
featureCards.forEach(card => {
    card.addEventListener('mouseenter', () => {
        const icon = card.querySelector('.feature-icon');
        if (icon) {
            icon.style.transform = 'scale(1.1) rotate(5deg)';
            icon.style.transition = 'transform 0.3s ease';
        }
    });
    
    card.addEventListener('mouseleave', () => {
        const icon = card.querySelector('.feature-icon');
        if (icon) {
            icon.style.transform = 'scale(1) rotate(0deg)';
        }
    });
});

// Parallax effect for gradient orbs
let mouseX = 0;
let mouseY = 0;

document.addEventListener('mousemove', (e) => {
    mouseX = e.clientX / window.innerWidth;
    mouseY = e.clientY / window.innerHeight;
});

function animateOrbs() {
    const orbs = document.querySelectorAll('.gradient-orb');
    orbs.forEach((orb, index) => {
        const speed = (index + 1) * 20;
        const x = mouseX * speed;
        const y = mouseY * speed;
        
        orb.style.transform = `translate(${x}px, ${y}px)`;
    });
    
    requestAnimationFrame(animateOrbs);
}

if (document.querySelector('.gradient-orb')) {
    animateOrbs();
}

// Sticky navbar background on scroll
const navbar = document.querySelector('.navbar');
if (navbar) {
    window.addEventListener('scroll', () => {
        if (window.scrollY > 50) {
            navbar.style.background = 'rgba(2, 6, 23, 0.95)';
        } else {
            navbar.style.background = 'rgba(2, 6, 23, 0.8)';
        }
    });
}

// Intersection Observer for fade-in animations
const observerOptions = {
    threshold: 0.1,
    rootMargin: '0px 0px -100px 0px'
};

const fadeInObserver = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
        if (entry.isIntersecting) {
            entry.target.style.opacity = '1';
            entry.target.style.transform = 'translateY(0)';
        }
    });
}, observerOptions);

// Add fade-in class to elements
document.querySelectorAll('.feature-card, .step, .about-content').forEach(el => {
    el.style.opacity = '0';
    el.style.transform = 'translateY(30px)';
    el.style.transition = 'opacity 0.6s ease, transform 0.6s ease';
    fadeInObserver.observe(el);
});

// Try It Now button - redirect to chat
const tryNowBtn = document.querySelector('.btn-primary');
if (tryNowBtn && tryNowBtn.textContent.includes('Try It Now')) {
    tryNowBtn.addEventListener('click', (e) => {
        e.preventDefault();
        window.location.href = '/chat';
    });
}

// Console easter egg
console.log('%c🚀 Sentiment Analyzer', 'font-size: 20px; font-weight: bold; color: #667eea;');
console.log('%cBuilt with DistilBERT & Flask', 'font-size: 14px; color: #8b5cf6;');
console.log('%c87.6% Accuracy | Real-time Analysis', 'font-size: 12px; color: #10b981;');
