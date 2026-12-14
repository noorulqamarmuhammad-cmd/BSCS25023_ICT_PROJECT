const chat = document.getElementById("chat");
const input = document.getElementById("input");
const button = document.getElementById("send");

// One id per page load = one chat.
// Refreshing the page starts a new chat.
const sessionId = crypto.randomUUID();

function addMessage(text, who) {
    const div = document.createElement("div");

    div.className = "msg " + who;
    div.textContent = text;

    chat.appendChild(div);
    chat.scrollTop = chat.scrollHeight;

    return div;
}

function addThinkingRobot() {
    const div = document.createElement("div");

    div.className = "msg bot thinking";

    div.innerHTML = `
        <div class="thinking-robot">
            <svg viewBox="0 0 60 60" fill="none"
                 xmlns="http://www.w3.org/2000/svg">

                <g class="robot-antenna">
                    <path d="M30 11 V6"
                          stroke="#657CBF" stroke-width="3"
                          stroke-linecap="round"/>
                    <circle cx="30" cy="5" r="3"
                            fill="#8299E7"/>
                </g>

                <rect x="5" y="18" width="50" height="35"
                      rx="12" fill="#DDE6FF"
                      stroke="#8299E7" stroke-width="2.5"/>

                <rect x="12" y="26" width="36" height="15"
                      rx="7" fill="#8299E7"/>

                <circle cx="21" cy="33.5" r="2.5"
                        fill="white"/>
                <circle cx="39" cy="33.5" r="2.5"
                        fill="white"/>

                <path d="M23 46 Q30 51 37 46"
                      stroke="#657CBF" stroke-width="2"
                      stroke-linecap="round"/>
            </svg>
        </div>

        <div class="thinking-content">
            <span class="thinking-label">Thinking</span>

            <div class="thinking-dots">
                <span></span>
                <span></span>
                <span></span>
            </div>
        </div>
    `;

    chat.appendChild(div);
    chat.scrollTop = chat.scrollHeight;

    return div;
}

async function send() {
    const message = input.value.trim();

    if (!message) return;

    addMessage(message, "user");

    input.value = "";
    button.disabled = true;

    const reply = addThinkingRobot();

    try {
        const response = await fetch("/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                message: message,
                session_id: sessionId
            })
        });

        if (!response.ok) {
            throw new Error("Server error " + response.status);
        }

        const data = await response.json();
        reply.textContent = data.answer;
    } catch (error) {
        reply.textContent = "Error: " + error.message;
    }

    button.disabled = false;
    input.focus();
    chat.scrollTop = chat.scrollHeight;
}

button.addEventListener("click", send);

input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
        send();
    }
});
