import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from torchvision.models import ResNet50_Weights
from PIL import Image
import io

# ==========================================
# 1. THE ENCODER: ResNet-50 Feature Extractor
# ==========================================
class EncoderCNN(nn.Module):
    def __init__(self, embed_size):
        super(EncoderCNN, self).__init__()
        # Load a pre-trained ResNet-50 model
        resnet = models.resnet50(weights=ResNet50_Weights.DEFAULT)
        
        # Freeze the weights so we don't retrain ResNet from scratch
        for param in resnet.parameters():
            param.requires_grad = False
            
        # Remove the final classification layer (the fc layer)
        modules = list(resnet.children())[:-1]
        self.resnet = nn.Sequential(*modules)
        
        # Add a linear layer to map ResNet features to our embedding size
        self.linear = nn.Linear(resnet.fc.in_features, embed_size)
        self.bn = nn.BatchNorm1d(embed_size, momentum=0.01)

    def forward(self, images):
        features = self.resnet(images)
        features = features.view(features.size(0), -1)  # Flatten
        features = self.bn(self.linear(features))
        return features


# ==========================================
# 2. THE DECODER: LSTM Text Generator
# ==========================================
class DecoderRNN(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers=1):
        super(DecoderRNN, self).__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, vocab_size)

    def forward(self, features, captions):
        # Drop the <end> token from captions during training alignment
        embeddings = self.embed(captions[:, :-1])
        
        # Concatenate image features and caption embeddings
        # Image feature becomes the "first word" fed into the LSTM
        embeddings = torch.cat((features.unsqueeze(1), embeddings), dim=1)
        
        hiddens, _ = self.lstm(embeddings)
        outputs = self.linear(hiddens)
        return outputs


# ==========================================
# 3. THE COMPLETE IMAGE CAPTIONING MODEL
# ==========================================
class ImageCaptioner(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size):
        super(ImageCaptioner, self).__init__()
        self.encoder = EncoderCNN(embed_size)
        self.decoder = DecoderRNN(embed_size, hidden_size, vocab_size)

    def sample(self, image_tensor, max_len=20):
        """Generates a caption for a given image tensor (Inference mode)"""
        output_ids = []
        with torch.no_grad():
            # Extract image features
            features = self.encoder(image_tensor).unsqueeze(1)
            states = None
            
            # Pass through LSTM step-by-step
            for _ in range(max_len):
                hiddens, states = self.decoder.lstm(features, states)
                outputs = self.decoder.linear(hiddens.squeeze(1))
                predicted = outputs.argmax(1)
                
                output_ids.append(predicted.item())
                
                # Use the predicted word as the next input
                features = self.decoder.embed(predicted).unsqueeze(1)
                
        return output_ids


# ==========================================
# 4. SIMULATION AND TESTING PIPELINE
# ==========================================
if __name__ == "__main__":
    print("Initializing Image Captioning AI...")

    # Define a toy vocabulary dictionary for demonstration purposes
    # In a real scenario, you'd build this from your training dataset text
    vocab = {
        0: "<pad>", 1: "<start>", 2: "<end>", 3: "a", 4: "dog", 
        5: "is", 6: "running", 7: "on", 8: "the", 9: "grass", 10: "cat"
    }
    vocab_size = len(vocab)
    
    # Hyperparameters
    EMBED_SIZE = 256
    HIDDEN_SIZE = 512
    
    # Initialize the complete model
    model = ImageCaptioner(embed_size=EMBED_SIZE, hidden_size=HIDDEN_SIZE, vocab_size=vocab_size)
    model.eval() # Set to evaluation mode

    # Image Preprocessing Transformation (Standard ResNet requirements)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Create a fake/dummy image in memory to simulate a real image file
    dummy_image = Image.new('RGB', (300, 300), color = 'red')
    
    # Process the image
    image_tensor = transform(dummy_image).unsqueeze(0) # Add batch dimension [1, 3, 224, 224]

    print("Generating caption for the image...")
    # Generate token IDs using our model's sample function
    predicted_indices = model.sample(image_tensor)

    # Convert Token IDs back to readable words
    generated_caption = []
    for idx in predicted_indices:
        word = vocab.get(idx, "<unk>")
        if word == "<end>":
            break
        if word not in ["<pad>", "<start>"]:
            generated_caption.append(word)
            
    caption_text = " ".join(generated_caption)
    
    print("-" * 40)
    print(f"AI Generated Caption: '{caption_text}'")
    print("-" * 40)
    print("\n[Note] Because this model uses untrained/random LSTM weights for demonstration, "
          "\nthe generated text will be random until you train it on a real dataset like Flickr8k.")


# ==========================================
# 5. HOW YOU WOULD TRAIN THIS (Blueprint)
# ==========================================
"""
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    for images, captions in dataloader:
        images = images.to(device)
        captions = captions.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        features = model.encoder(images)
        outputs = model.decoder(features, captions)
        
        # Calculate loss (ignoring padding)
        loss = criterion(outputs.view(-1, vocab_size), captions.view(-1))
        
        # Backward pass & optimize
        loss.backward()
        optimizer.step()
"""