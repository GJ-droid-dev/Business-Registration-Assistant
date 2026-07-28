import re

def build():
    # Read the two source files
    chat_file = r"c:\Users\jangr\Documents\Documents Assistant\stitch_chat_assistant_landing_page\stitch_chat_assistant_landing_page\business_assistant_chat_workflows\code.html"
    home_file = r"c:\Users\jangr\Documents\Documents Assistant\stitch_chat_assistant_landing_page\stitch_chat_assistant_landing_page\business_assistant_home\code.html"
    
    with open(chat_file, "r", encoding="utf-8") as f:
        chat_html = f.read()
        
    with open(home_file, "r", encoding="utf-8") as f:
        home_html = f.read()
        
    # Extract the <main> block from home_html
    main_match = re.search(r'<main.*?</main>', home_html, re.DOTALL)
    if not main_match:
        print("Failed to find main in home")
        return
    home_main = main_match.group(0)
    
    # In the chat_html, replace the <main> block with home_main
    # BUT we want to keep the chat <main> attributes to make sure it looks right
    chat_html = re.sub(r'<main.*?</main>', home_main, chat_html, flags=re.DOTALL)
    
    # We also need to add an ID to main so we can manipulate it
    chat_html = chat_html.replace('<main class="', '<main id="chat-container" class="')
    
    # The home main contains example buttons. Let's add class 'example-btn' to them
    chat_html = chat_html.replace('class="px-4 py-2 rounded-full', 'class="example-btn px-4 py-2 rounded-full')
    
    # Now we need to inject the JavaScript.
    # We'll replace the existing <script> block at the end.
    
    custom_js = """
    <script>
        document.addEventListener('DOMContentLoaded', () => {
            const textarea = document.getElementById('chat-input');
            const sendBtn = document.getElementById('send-btn');
            const mainContent = document.getElementById('chat-container');
            let isFirstMessage = true;

            // Templates for different message types
            const templates = {
                user: (text) => `
                    <div class="flex flex-col items-end w-full mt-6 animate-fade-in">
                        <div class="bg-surface-container-low border border-border-subtle p-padding-card rounded-lg max-w-[85%] text-right">
                            <p class="font-body-lg text-body-lg text-text-main">${escapeHtml(text)}</p>
                        </div>
                        <span class="font-caption text-caption text-text-muted mt-2 mr-2">Just now</span>
                    </div>
                `,
                loading: () => `
                    <div id="loading-bubble" class="flex flex-col items-start w-full mt-6">
                        <div class="bg-surface-container-lowest border border-border-subtle p-padding-card rounded-lg flex items-center gap-2">
                            <div class="w-2 h-2 rounded-full bg-primary animate-bounce"></div>
                            <div class="w-2 h-2 rounded-full bg-primary animate-bounce" style="animation-delay: 0.2s"></div>
                            <div class="w-2 h-2 rounded-full bg-primary animate-bounce" style="animation-delay: 0.4s"></div>
                        </div>
                    </div>
                `,
                factual: (data) => `
                    <div class="flex flex-col items-start w-full mt-6 animate-fade-in">
                        <div class="bg-surface-container-lowest border border-border-subtle p-padding-card rounded-lg max-w-[85%] w-full flex flex-col gap-inline-gap">
                            <p class="font-body-lg text-body-lg text-text-main">${escapeHtml(data.answer)}</p>
                            <div class="w-full h-px bg-border-subtle my-2"></div>
                            <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                                ${data.source_url ? `
                                <a class="inline-flex items-center gap-2 px-4 py-2 bg-primary text-on-primary rounded font-label-bold text-label-bold hover:bg-primary-container transition-colors w-fit" href="${data.source_url}" target="_blank">
                                    <span>View Official Source</span>
                                    <span class="material-symbols-outlined text-[18px]">open_in_new</span>
                                </a>` : ''}
                                <span class="font-caption text-caption text-text-muted">Sourced: ${data.last_updated || 'Recent'}</span>
                            </div>
                        </div>
                    </div>
                `,
                advisory: (data) => `
                    <div class="flex flex-col items-start w-full mt-6 animate-fade-in">
                        <div class="bg-surface-container-lowest border border-india-saffron p-padding-card rounded-lg max-w-[85%] w-full flex flex-col gap-inline-gap relative overflow-hidden">
                            <div class="absolute left-0 top-0 bottom-0 w-1 bg-india-saffron"></div>
                            <div class="flex items-center gap-2 text-on-tertiary-fixed-variant mb-2 pl-2">
                                <span class="material-symbols-outlined">warning</span>
                                <span class="font-label-bold text-label-bold">Advisory Limitation</span>
                            </div>
                            <p class="font-body-lg text-body-lg text-text-main pl-2">${escapeHtml(data.answer)}</p>
                            <div class="w-full h-px bg-border-subtle my-2 pl-2"></div>
                            <div class="pl-2">
                                ${data.educational_link ? `
                                <a class="inline-flex items-center gap-2 px-4 py-2 border border-primary text-primary rounded font-label-bold text-label-bold hover:bg-primary hover:bg-opacity-5 transition-colors w-fit" href="${data.educational_link}" target="_blank">
                                    <span>Learn More</span>
                                    <span class="material-symbols-outlined text-[18px]">arrow_forward</span>
                                </a>` : ''}
                            </div>
                        </div>
                    </div>
                `,
                pii: (data) => `
                    <div class="flex flex-col items-start w-full mt-6 animate-fade-in">
                        <div class="bg-error-container border border-error bg-opacity-30 p-padding-card rounded-lg max-w-[85%] w-full flex flex-col gap-inline-gap relative overflow-hidden">
                            <div class="absolute left-0 top-0 bottom-0 w-1 bg-error"></div>
                            <div class="flex items-center gap-2 text-on-error-container mb-2 pl-2">
                                <span class="material-symbols-outlined">gpp_bad</span>
                                <span class="font-label-bold text-label-bold">Privacy Protection Triggered</span>
                            </div>
                            <p class="font-body-lg text-body-lg text-on-error-container pl-2">${escapeHtml(data.answer)}</p>
                        </div>
                    </div>
                `,
                out_of_scope: (data) => `
                    <div class="flex flex-col items-start w-full mt-6 animate-fade-in">
                        <div class="bg-surface-container-highest border border-border-subtle p-padding-card rounded-lg max-w-[85%] w-full flex flex-col gap-inline-gap">
                            <div class="flex items-center gap-2 text-text-muted mb-2">
                                <span class="material-symbols-outlined">policy</span>
                                <span class="font-label-bold text-label-bold">Out of Scope</span>
                            </div>
                            <p class="font-body-lg text-body-lg text-text-main">${escapeHtml(data.answer)}</p>
                        </div>
                    </div>
                `
            };

            function escapeHtml(unsafe) {
                return (unsafe||"").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#039;");
            }

            // Auto-resize textarea
            textarea.addEventListener('input', function() {
                this.style.height = '48px';
                this.style.height = (this.scrollHeight) + 'px';
                if (this.value.trim().length > 0) {
                    sendBtn.removeAttribute('disabled');
                } else {
                    sendBtn.setAttribute('disabled', 'true');
                }
            });

            const handleSend = async (forcedMessage = null) => {
                const message = forcedMessage || textarea.value.trim();
                if (!message) return;

                if (isFirstMessage) {
                    mainContent.innerHTML = ''; // Clear welcome screen
                    isFirstMessage = false;
                }

                // Add user message
                mainContent.insertAdjacentHTML('beforeend', templates.user(message));
                textarea.value = '';
                textarea.style.height = '48px';
                sendBtn.setAttribute('disabled', 'true');
                
                // Add loading
                mainContent.insertAdjacentHTML('beforeend', templates.loading());
                window.scrollTo(0, document.body.scrollHeight);

                try {
                    const response = await fetch('/api/chat', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ query: message })
                    });
                    
                    const loading = document.getElementById('loading-bubble');
                    if (loading) loading.remove();
                    
                    if (response.status === 429) {
                        mainContent.insertAdjacentHTML('beforeend', templates.pii({answer: "Rate limit exceeded. Please wait a moment before asking another question."}));
                    } else if (response.ok) {
                        const data = await response.json();
                        if (data.classification === 'factual') {
                            mainContent.insertAdjacentHTML('beforeend', templates.factual(data));
                        } else if (data.classification === 'advisory') {
                            mainContent.insertAdjacentHTML('beforeend', templates.advisory(data));
                        } else if (data.classification === 'pii_detected') {
                            mainContent.insertAdjacentHTML('beforeend', templates.pii(data));
                        } else {
                            mainContent.insertAdjacentHTML('beforeend', templates.out_of_scope(data));
                        }
                    } else {
                        mainContent.insertAdjacentHTML('beforeend', templates.out_of_scope({answer: "Server error occurred."}));
                    }
                } catch (error) {
                    const loading = document.getElementById('loading-bubble');
                    if (loading) loading.remove();
                    mainContent.insertAdjacentHTML('beforeend', templates.out_of_scope({answer: "Network error occurred."}));
                }
                window.scrollTo(0, document.body.scrollHeight);
            };

            sendBtn.addEventListener('click', () => handleSend());
            
            textarea.addEventListener('keydown', (e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    handleSend();
                }
            });
            
            // Handle example buttons
            document.querySelectorAll('.example-btn').forEach(btn => {
                btn.addEventListener('click', (e) => {
                    const text = e.target.innerText.replace(/"/g, '').trim();
                    handleSend(text);
                });
            });
            
            sendBtn.setAttribute('disabled', 'true');
        });
    </script>
    </body>
    """
    
    chat_html = re.sub(r'<script>.*?</script>\s*</body>', custom_js, chat_html, flags=re.DOTALL)
    
    # Write to frontend/index.html
    with open(r"c:\Users\jangr\Documents\Documents Assistant\biz-reg-india\frontend\index.html", "w", encoding="utf-8") as f:
        f.write(chat_html)
        
    print("Frontend built successfully!")

if __name__ == "__main__":
    build()
