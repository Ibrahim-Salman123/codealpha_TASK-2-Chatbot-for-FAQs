import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import threading
from datetime import datetime

# Download required NLTK data
print("Downloading NLTK data...")
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('omw-1.4', quiet=True)


class TextPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.punctuation = set(string.punctuation)

    def preprocess_text(self, text):
        """Clean and preprocess text"""
        if not isinstance(text, str):
            return ""

        # Convert to lowercase
        text = text.lower()

        # Remove punctuation and numbers
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\d+', '', text)

        # Tokenize
        tokens = word_tokenize(text)

        # Remove stopwords and short tokens
        tokens = [token for token in tokens if token not in self.stop_words and len(token) > 2]

        # Lemmatize
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens]

        return ' '.join(tokens)

    def preprocess_dataset(self, questions):
        """Preprocess all questions in the dataset"""
        return [self.preprocess_text(q) for q in questions]


class FAQChatbot:
    def __init__(self, faq_data):
        self.faq_data = faq_data
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer()
        self._train_model()
        self.setup_intent_keywords()

    def _train_model(self):
        """Train the TF-IDF vectorizer on FAQ questions"""
        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.faq_data['processed_questions']
        )

    def setup_intent_keywords(self):
        """Define keywords for different intents"""
        self.intent_keywords = {
            'materials': ['material', 'made', 'composition', 'ingredient', 'fabric', 'what'],
            'shipping': ['ship', 'delivery', 'deliver', 'shipping', 'arrive', 'track', 'when', 'how long'],
            'returns': ['return', 'refund', 'exchange', 'policy', 'warranty', 'send back'],
            'animal': ['cruelty', 'animal', 'vegan', 'test', 'bunny', 'free'],
            'payment': ['pay', 'payment', 'card', 'credit', 'money', 'accept'],
            'contact': ['contact', 'call', 'email', 'phone', 'support', 'reach'],
            'certification': ['certify', 'certification', 'organic', 'standard', 'quality'],
            'care': ['care', 'wash', 'clean', 'maintain', 'instruction', 'use']
        }

    def detect_intent(self, question):
        """Detect the intent of the question"""
        question_lower = question.lower()
        intent_scores = {}

        for intent, keywords in self.intent_keywords.items():
            score = sum(1 for keyword in keywords if keyword in question_lower)
            if score > 0:
                intent_scores[intent] = score

        if intent_scores:
            return max(intent_scores.items(), key=lambda x: x[1])[0]
        return 'general'

    def find_best_match(self, user_question, threshold=0.3):
        """Find the best matching FAQ for a user question"""
        # Preprocess user question
        processed_question = self.preprocessor.preprocess_text(user_question)

        if not processed_question:
            return None, 0

        # Transform user question to TF-IDF vector
        user_vector = self.vectorizer.transform([processed_question])

        # Calculate cosine similarity
        similarities = cosine_similarity(user_vector, self.tfidf_matrix)
        best_match_idx = np.argmax(similarities)
        best_similarity = similarities[0, best_match_idx]

        if best_similarity >= threshold:
            return best_match_idx, best_similarity
        else:
            return None, best_similarity

    def get_response(self, user_question):
        """Get chatbot response for user question"""
        best_match_idx, similarity_score = self.find_best_match(user_question)
        intent = self.detect_intent(user_question)

        if best_match_idx is not None:
            response = self.faq_data['answers'][best_match_idx]
            question = self.faq_data['questions'][best_match_idx]
            return {
                'response': response,
                'matched_question': question,
                'similarity_score': round(similarity_score, 3),
                'detected_intent': intent,
                'status': 'success'
            }
        else:
            # Provide intent-based fallback responses
            fallback_responses = {
                'materials': "I can help with product material questions. Our products use sustainable materials like bamboo, organic cotton, and recycled materials.",
                'shipping': "For shipping questions, we typically deliver in 3-5 business days with express options available.",
                'returns': "Our return policy allows 30-day returns for unused items. Contact support for specific cases.",
                'animal': "All our products are cruelty-free and many are vegan-friendly.",
                'payment': "We accept various payment methods including credit cards and digital wallets.",
                'contact': "You can contact us at support@ecoproducts.com or call +1-800-ECO-HELP.",
                'general': "I'm sorry, I couldn't find a good match for your question. Please try rephrasing or contact our support team for assistance."
            }

            response = fallback_responses.get(intent, fallback_responses['general'])

            return {
                'response': response,
                'matched_question': None,
                'similarity_score': round(similarity_score, 3),
                'detected_intent': intent,
                'status': 'no_match'
            }


class ChatUI:
    def __init__(self, chatbot):
        self.chatbot = chatbot
        self.setup_ui()

    def setup_ui(self):
        """Setup the chat interface"""
        self.root = tk.Tk()
        self.root.title("Chatbot for FAQs")
        self.root.geometry("800x600")
        self.root.configure(bg='#f0f8f0')

        # Apply a modern theme
        self.style = ttk.Style()
        self.style.theme_use('clam')

        self.setup_styles()
        self.create_widgets()

    def setup_styles(self):
        """Configure custom styles for widgets"""
        self.style.configure('Title.TLabel',
                             background='#2e8b57',
                             foreground='white',
                             font=('Arial', 16, 'bold'),
                             padding=10)

        self.style.configure('User.TFrame',
                             background='#e6f3ff')
        self.style.configure('Bot.TFrame',
                             background='#f0fff0')

        self.style.configure('User.TLabel',
                             background='#e6f3ff',
                             foreground='#0066cc',
                             font=('Arial', 10),
                             padding=8,
                             wraplength=500)

        self.style.configure('Bot.TLabel',
                             background='#f0fff0',
                             foreground='#2e8b57',
                             font=('Arial', 10),
                             padding=8,
                             wraplength=500)

        self.style.configure('Info.TLabel',
                             background='#f0f8f0',
                             foreground='#666666',
                             font=('Arial', 8),
                             padding=4)

        self.style.configure('Send.TButton',
                             background='#2e8b57',
                             foreground='white',
                             font=('Arial', 10, 'bold'))

    def create_widgets(self):
        """Create all UI widgets"""
        # Header
        header_frame = ttk.Frame(self.root, style='Title.TLabel')
        header_frame.pack(fill='x', padx=5, pady=5)

        title_label = ttk.Label(header_frame,
                                text="Chatbot for FAQs",
                                style='Title.TLabel')
        title_label.pack()

        # Chat area
        self.chat_frame = ttk.Frame(self.root)
        self.chat_frame.pack(fill='both', expand=True, padx=10, pady=5)

        # Create scrollable chat area
        self.chat_area = scrolledtext.ScrolledText(
            self.chat_frame,
            wrap=tk.WORD,
            width=80,
            height=25,
            font=('Arial', 10),
            bg='#fafafa',
            state='disabled'
        )
        self.chat_area.pack(fill='both', expand=True, padx=5, pady=5)

        # Input area
        input_frame = ttk.Frame(self.root)
        input_frame.pack(fill='x', padx=10, pady=10)

        self.input_entry = ttk.Entry(
            input_frame,
            font=('Arial', 12),
            width=60
        )
        self.input_entry.pack(side='left', fill='x', expand=True, padx=(0, 10))
        self.input_entry.bind('<Return>', lambda e: self.send_message())

        send_button = ttk.Button(
            input_frame,
            text="Send",
            command=self.send_message,
            style='Send.TButton'
        )
        send_button.pack(side='right')

        # Buttons frame
        buttons_frame = ttk.Frame(self.root)
        buttons_frame.pack(fill='x', padx=10, pady=5)

        ttk.Button(buttons_frame,
                   text="📋 View All FAQs",
                   command=self.show_faqs).pack(side='left', padx=5)

        ttk.Button(buttons_frame,
                   text="❓ Help Topics",
                   command=self.show_help).pack(side='left', padx=5)

        ttk.Button(buttons_frame,
                   text="🧹 Clear Chat",
                   command=self.clear_chat).pack(side='left', padx=5)

        ttk.Button(buttons_frame,
                   text="🚪 Exit",
                   command=self.root.quit).pack(side='right', padx=5)

        # Add welcome message
        self.add_bot_message(
            "Hello! I'm your Eco-Friendly Products assistant. 🌱\nHow can I help you today? You can ask about materials, shipping, returns, or any other product questions!")

    def add_message(self, message, is_user=False, info_text=None):
        """Add a message to the chat area"""
        self.chat_area.config(state='normal')

        # Get current time
        timestamp = datetime.now().strftime("%H:%M")

        # Add message with appropriate styling
        if is_user:
            self.chat_area.insert('end', f"\n👤 You ({timestamp}):\n", 'user_header')
            self.chat_area.insert('end', f"{message}\n\n", 'user_message')
        else:
            self.chat_area.insert('end', f"\n🤖 Bot ({timestamp}):\n", 'bot_header')
            self.chat_area.insert('end', f"{message}\n\n", 'bot_message')

            # Add info text if provided
            if info_text:
                self.chat_area.insert('end', f"{info_text}\n", 'info_text')

        self.chat_area.config(state='disabled')
        self.chat_area.see('end')

    def add_bot_message(self, message, info_text=None):
        """Add a bot message with optional info text"""
        self.add_message(message, is_user=False, info_text=info_text)

    def add_user_message(self, message):
        """Add a user message"""
        self.add_message(message, is_user=True)

    def send_message(self):
        """Send user message and get bot response"""
        user_input = self.input_entry.get().strip()

        if not user_input:
            return

        # Clear input field
        self.input_entry.delete(0, 'end')

        # Add user message to chat
        self.add_user_message(user_input)

        # Disable input during processing
        self.input_entry.config(state='disabled')

        # Process message in a separate thread to keep UI responsive
        threading.Thread(target=self.process_message, args=(user_input,), daemon=True).start()

    def process_message(self, user_input):
        """Process user message and generate response"""
        try:
            # Get bot response
            response = self.chatbot.get_response(user_input)

            # Prepare info text
            info_text = ""
            if response['status'] == 'success':
                info_text = f"🔍 Matched: '{response['matched_question']}'\n"
                info_text += f"📊 Confidence: {response['similarity_score'] * 100:.1f}%"
            else:
                info_text = f"⚠️ No exact match found (confidence: {response['similarity_score'] * 100:.1f}%)\n"
                info_text += f"🎯 Detected intent: {response['detected_intent']}"

                if response['similarity_score'] < 0.5:
                    info_text += "\n💡 Try: Be more specific or check our FAQ list"

            # Update UI in main thread
            self.root.after(0, self.update_chat, response['response'], info_text)

        except Exception as e:
            error_msg = "Sorry, I encountered an error. Please try again."
            self.root.after(0, self.update_chat, error_msg, f"Error: {str(e)}")

    def update_chat(self, message, info_text):
        """Update chat with bot response and re-enable input"""
        self.add_bot_message(message, info_text)
        self.input_entry.config(state='normal')
        self.input_entry.focus()

    def show_faqs(self):
        """Show all available FAQs in a new window"""
        faq_window = tk.Toplevel(self.root)
        faq_window.title("All FAQs")
        faq_window.geometry("700x500")
        faq_window.configure(bg='#f0f8f0')

        # Create scrollable text area
        faq_text = scrolledtext.ScrolledText(
            faq_window,
            wrap=tk.WORD,
            width=80,
            height=30,
            font=('Arial', 10),
            bg='#fafafa'
        )
        faq_text.pack(fill='both', expand=True, padx=10, pady=10)

        # Add all FAQs
        faq_text.insert('1.0', "📚 All Available FAQs\n\n")
        for i, (q, a) in enumerate(zip(self.chatbot.faq_data['questions'],
                                       self.chatbot.faq_data['answers']), 1):
            faq_text.insert('end', f"{i}. Q: {q}\n")
            faq_text.insert('end', f"   A: {a}\n\n")

        faq_text.config(state='disabled')

    def show_help(self):
        """Show help topics"""
        help_text = """🤖 Available FAQ Topics:

• Product materials and composition
• Shipping, delivery, and tracking
• Returns, refunds, and policies
• Animal testing and vegan products
• Payment methods and security
• Customer support and contact
• Product certifications and quality
• Product care and maintenance

💡 Tips:
- Be specific with your questions
- Use keywords related to your concern
- Check 'View All FAQs' for complete list"""

        messagebox.showinfo("Help Topics", help_text)

    def clear_chat(self):
        """Clear the chat history"""
        self.chat_area.config(state='normal')
        self.chat_area.delete('1.0', 'end')
        self.chat_area.config(state='disabled')

        # Add welcome message back
        self.add_bot_message("Hello! I'm your Eco-Friendly Products assistant. 🌱\nHow can I help you today?")

    def run(self):
        """Start the chat UI"""
        # Configure text tags for styling
        self.chat_area.tag_configure('user_header', foreground='#0066cc', font=('Arial', 9, 'bold'))
        self.chat_area.tag_configure('user_message', foreground='#0066cc', font=('Arial', 10))
        self.chat_area.tag_configure('bot_header', foreground='#2e8b57', font=('Arial', 9, 'bold'))
        self.chat_area.tag_configure('bot_message', foreground='#2e8b57', font=('Arial', 10))
        self.chat_area.tag_configure('info_text', foreground='#666666', font=('Arial', 8))

        self.root.mainloop()


def main():
    # Sample FAQs for Eco-Friendly Products
    faqs = {
        "questions": [
            "What are your products made of?",
            "Are your products biodegradable?",
            "How long does shipping take?",
            "Do you offer international shipping?",
            "What is your return policy?",
            "Are your products cruelty-free?",
            "How do I track my order?",
            "Do you have vegan products?",
            "What payment methods do you accept?",
            "How can I contact customer service?",
            "Are your packaging materials eco-friendly?",
            "Do you offer bulk discounts?",
            "What certifications do your products have?",
            "How do I care for bamboo products?",
            "Are your products safe for children?"
        ],
        "answers": [
            "Our products are made from sustainable materials like bamboo, organic cotton, recycled plastics, and natural fibers.",
            "Yes, most of our products are biodegradable and we clearly label the biodegradability timeline for each item.",
            "Standard shipping takes 3-5 business days. Express shipping is available for 1-2 day delivery.",
            "Yes, we ship to over 50 countries worldwide. Shipping costs vary by destination.",
            "We offer a 30-day return policy for unused items in original packaging. Eco-friendly products may have specific return guidelines.",
            "Absolutely! All our products are cruelty-free and never tested on animals.",
            "You'll receive a tracking number via email once your order ships. You can also track it in your account dashboard.",
            "Yes, we have a wide range of vegan products that are clearly labeled on our website.",
            "We accept credit cards, PayPal, Apple Pay, Google Pay, and select cryptocurrencies.",
            "You can reach us at support@ecoproducts.com or call +1-800-ECO-HELP during business hours.",
            "Yes, we use recycled and biodegradable packaging materials to minimize environmental impact.",
            "Yes, we offer volume discounts for orders over $500. Contact our sales team for custom quotes.",
            "Our products have various certifications including USDA Organic, Fair Trade, Leaping Bunny, and Forest Stewardship Council.",
            "Bamboo products should be hand-washed with mild soap and air-dried. Avoid dishwashers and harsh chemicals.",
            "Yes, all our products are non-toxic and safe for children. However, always supervise children with small items."
        ]
    }

    # Create DataFrame and preprocess
    faq_df = pd.DataFrame(faqs)
    preprocessor = TextPreprocessor()
    faq_df['processed_questions'] = preprocessor.preprocess_dataset(faq_df['questions'])

    # Initialize chatbot
    chatbot = FAQChatbot(faq_df)

    # Start the chat UI
    chat_ui = ChatUI(chatbot)
    chat_ui.run()


if __name__ == "__main__":
    main()