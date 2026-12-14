const questionInput = document.getElementById("question");


// Allow Enter key to send question

questionInput.addEventListener("keydown", function(event) {

    if (event.key === "Enter") {

        askQuestion();

    }

});


async function askQuestion() {

    const question = questionInput.value.trim();

    if (!question) {

        return;

    }


    // Add user message

    addMessage(
        question,
        "user"
    );


    // Clear input

    questionInput.value = "";


    // Show loading

    document.getElementById("loading").style.display = "block";

    document.getElementById("send-button").disabled = true;


    try {

        const response = await fetch(
            "/ask",
            {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({
                    question: question
                })
            }
        );


        const data = await response.json();


        // Add assistant response

        addMessage(
            data.answer,
            "assistant"
        );


        // Show retrieved context

        document.getElementById("context").textContent =
            data.context || "No context retrieved.";


    } catch (error) {

        addMessage(
            "Something went wrong: " + error,
            "assistant"
        );

    }


    // Hide loading

    document.getElementById("loading").style.display = "none";

    document.getElementById("send-button").disabled = false;

}


function addMessage(text, type) {

    const chatBox =
        document.getElementById("chat-box");


    const message =
        document.createElement("div");

    message.className =
        "message " + type;


    const content =
        document.createElement("div");

    content.className =
        "message-content";


    content.textContent = text;


    message.appendChild(content);

    chatBox.appendChild(message);


    // Scroll to bottom

    chatBox.scrollTop =
        chatBox.scrollHeight;

}


function toggleContext() {

    const context =
        document.getElementById("context");


    if (context.style.display === "none") {

        context.style.display = "block";

    } else {

        context.style.display = "none";

    }

}