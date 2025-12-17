import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
import numpy as np
import random
from PIL import Image

# 1. THE BRAIN
class SiameseTwin(nn.Module):
    def __init__(self):
        super(SiameseTwin, self).__init__()
        self.backbone = models.resnet18(pretrained=False) 
        self.backbone.fc = nn.Linear(512, 128)
    def forward(self, x): return self.backbone(x)

# 2. THE SHREDDER (Creates the puzzle from your fixed images)
def virtual_shredder(image, num_strips=8):
    img_array = np.array(image)
    h, w, _ = img_array.shape
    strip_w = w // num_strips
    
    # Slice the intact image into strips
    strips = [img_array[:, i*strip_w:(i+1)*strip_w] for i in range(num_strips)]
    
    # Shuffle them so the AI has to work!
    shuffled_strips = strips.copy()
    random.shuffle(shuffled_strips)
    return shuffled_strips, strips # Returns the mess and the original for comparison

# IMPROVEMENT 1: Better Image Pre-processing
def get_similarity(edge1, edge2, model):
    transform = T.Compose([
        T.ToPILImage(),
        T.Resize((224, 224)),
        T.Grayscale(num_output_channels=3), # Documents are mostly B&W, this helps focus on text
        T.ToTensor(),
        T.Normalize([0.5], [0.5]) # Simpler normalization for text
    ])
    
    t1 = transform(edge1).unsqueeze(0)
    t2 = transform(edge2).unsqueeze(0)
    
    with torch.no_grad():
        # IMPROVEMENT 2: L2 Normalization (Cosine Similarity logic)
        feat1 = model(t1)
        feat2 = model(t2)
        feat1 = torch.nn.functional.normalize(feat1, p=2, dim=1)
        feat2 = torch.nn.functional.normalize(feat2, p=2, dim=1)
        
        # Calculate distance
        dist = torch.norm(feat1 - feat2)
    return dist.item()

# IMPROVEMENT 3: Smart Edge Extraction
# Instead of 20 pixels, we use a 40-pixel "Anchor Zone" to capture more text context
def solve_puzzle_v2(shreds, model):
    temp_shreds = shreds.copy()
    ordered = [temp_shreds.pop(0)] 
    
    while temp_shreds:
        # We look deeper into the shred (last 40 pixels) for better context
        right_anchor = ordered[-1][:, -40:] 
        
        best_idx = 0
        min_dist = float('inf')
        
        for i, candidate in enumerate(temp_shreds):
            left_edge = candidate[:, :40]
            dist = get_similarity(right_anchor, left_edge, model)
            
            # IMPROVEMENT 4: Add a penalty for 'Blank' edges
            # If the edge is pure white, we increase the distance to avoid false matches
            if np.mean(left_edge) > 250: 
                dist += 0.5 
                
            if dist < min_dist:
                min_dist = dist
                best_idx = i
        
        ordered.append(temp_shreds.pop(best_idx))
    return np.hstack(ordered)

# 4. STREAMLIT UI
st.title("🧩 Siamese Document Reconstructor")
st.write("Upload a fixed document from your dataset; the AI will shred and then reconstruct it.")

uploaded_file = st.file_uploader("Upload a Document (Email/Resume/Invoice)", type=['png', 'jpg', 'jpeg'])

if uploaded_file:
    original_img = Image.open(uploaded_file).convert("RGB")
    st.image(original_img, caption="Original Document (Fixed)", width=400)
    
    if st.button("Step 1: Shred and Shuffle"):
        st.session_state.shreds, _ = virtual_shredder(original_img)
        st.image(np.hstack(st.session_state.shreds), caption="The Puzzle (Randomized Shreds)")

    if "shreds" in st.session_state and st.button("Step 2: AI Reconstruction"):
        # Load your Siamese Brain
        model = SiameseTwin()
        model.load_state_dict(torch.load("siamese_brain.pt", map_location="cpu"))
        model.eval()
        
        # Solving logic
        temp_shreds = st.session_state.shreds.copy()
        ordered = [temp_shreds.pop(0)]
        
        while temp_shreds:
            right_edge = ordered[-1][:, -20:]
            best_idx = 0
            min_dist = float('inf')
            
            for i, candidate in enumerate(temp_shreds):
                dist = get_similarity(right_edge, candidate[:, :20], model)
                if dist < min_dist:
                    min_dist, best_idx = dist, i
            ordered.append(temp_shreds.pop(best_idx))
            
        st.image(np.hstack(ordered), caption="AI Reconstructed Result")
        st.success("Reconstruction Complete using Siamese Metric Learning!")
