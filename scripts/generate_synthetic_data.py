#!/usr/bin/env python3
"""Generate synthetic medical data for testing."""
import argparse
import numpy as np
from PIL import Image, ImageDraw
import pandas as pd
from pathlib import Path
from tqdm import tqdm


def generate_xray_image(condition: str, image_id: int, size=(224, 224)):
    """Generate synthetic chest X-ray."""
    # Base grayscale
    img = np.random.randint(60, 140, size, dtype=np.uint8)
    img_pil = Image.fromarray(img).convert("RGB")
    draw = ImageDraw.Draw(img_pil)

    # Draw lung structures
    # Left lung
    draw.ellipse([40, 50, 110, 170], fill=(75, 75, 75), outline=(55, 55, 55), width=2)
    # Right lung
    draw.ellipse([114, 50, 184, 170], fill=(75, 75, 75), outline=(55, 55, 55), width=2)

    # Heart shadow
    draw.ellipse([85, 90, 139, 150], fill=(65, 65, 65), outline=(45, 45, 45), width=2)

    # Add condition-specific features
    if condition == "Pneumonia":
        # White consolidation in lower lobe
        draw.ellipse([55, 130, 95, 165], fill=(190, 190, 190), outline=(170, 170, 170))
        draw.ellipse([60, 135, 90, 160], fill=(210, 210, 210))

    elif condition == "Effusion":
        # Fluid at bases (meniscus shape)
        draw.rectangle([40, 155, 110, 170], fill=(210, 210, 210))
        draw.rectangle([114, 155, 184, 170], fill=(210, 210, 210))
        # Curved top
        draw.ellipse([40, 145, 110, 165], fill=(200, 200, 200))
        draw.ellipse([114, 145, 184, 165], fill=(200, 200, 200))

    elif condition == "Cardiomegaly":
        # Enlarged heart
        draw.ellipse([75, 80, 149, 160], fill=(50, 50, 50), outline=(30, 30, 30), width=3)

    elif condition == "Atelectasis":
        # Collapsed region (triangular)
        points = [(65, 90), (95, 90), (80, 120)]
        draw.polygon(points, fill=(160, 160, 160))
        draw.line(points + [points[0]], fill=(140, 140, 140), width=2)

    # Add noise for realism
    img_array = np.array(img_pil)
    noise = np.random.normal(0, 15, img_array.shape).astype(np.int16)
    img_array = np.clip(img_array.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Add subtle gradients (darker at edges)
    y, x = np.ogrid[:size[0], :size[1]]
    center_y, center_x = size[0] // 2, size[1] // 2
    distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    max_distance = np.sqrt(center_x**2 + center_y**2)
    vignette = 1 - (distance / (max_distance * 1.5))
    vignette = np.clip(vignette, 0.7, 1.0)

    for c in range(3):
        img_array[:, :, c] = np.clip(
            img_array[:, :, c] * vignette, 0, 255
        ).astype(np.uint8)

    return Image.fromarray(img_array)


def generate_clinical_notes(condition: str):
    """Generate synthetic clinical notes."""
    templates = {
        "Normal": [
            "Patient presents for routine chest X-ray. No acute complaints. Lungs are clear. No focal consolidation, effusion, or pneumothorax. Heart size normal.",
            "Asymptomatic screening exam. Physical examination unremarkable. No respiratory distress noted. Clear breath sounds bilaterally.",
            "Follow-up imaging. Patient reports feeling well. No cough, fever, or dyspnea. Vital signs stable.",
        ],
        "Pneumonia": [
            "65-year-old male with 5-day history of fever (101°F), productive cough with yellow sputum, and pleuritic chest pain. Crackles heard on auscultation of right lower lobe.",
            "Patient presents with acute onset dyspnea, fever, and chills. Temperature 102.3°F. Decreased breath sounds and dullness to percussion in left base. WBC elevated at 15,000.",
            "72-year-old female with worsening cough, fever for 3 days, and shortness of breath. History of COPD. Oxygen saturation 89% on room air. Rhonchi noted bilaterally.",
            "Post-operative patient, day 7. Developed fever overnight. Productive cough with green sputum. Chest pain with deep inspiration. Recent immobilization.",
        ],
        "Effusion": [
            "Patient with known CHF presenting with progressive dyspnea over 2 weeks. Bilateral lower extremity edema noted. JVP elevated. Reduced breath sounds at both lung bases.",
            "58-year-old male with cirrhosis. Increased abdominal girth and new shortness of breath. Dullness to percussion at right base. Decreased tactile fremitus.",
            "History of metastatic lung cancer. New complaint of dyspnea on exertion. Pleuritic chest pain right-sided. Weight loss of 10 lbs in past month.",
            "Post-pneumonia patient with persistent dyspnea. Temperature normal. Decreased breath sounds left base. No improvement with antibiotics.",
        ],
        "Cardiomegaly": [
            "Patient with long-standing hypertension (20 years), poorly controlled. Presents for routine follow-up. Currently on lisinopril and metoprolol. Mild dyspnea on exertion.",
            "72-year-old with history of myocardial infarction 5 years ago. Known dilated cardiomyopathy. NYHA class II heart failure. Ejection fraction 35% on recent echo.",
            "Presenting with fatigue and orthopnea. Three-pillow orthopnea reported. Bilateral lower extremity pitting edema. S3 gallop heard on cardiac auscultation.",
            "History of aortic stenosis. Progressive exertional dyspnea. Chest pressure with activity. Syncope episode 2 weeks ago.",
        ],
        "Atelectasis": [
            "Post-operative day 3 status-post abdominal surgery. Decreased breath sounds in right lower lobe. Splinting due to incisional pain. Shallow breathing noted.",
            "Patient with rib fractures from motor vehicle accident. Pleuritic chest pain. Reluctance to take deep breaths. Reduced chest wall excursion on left.",
            "Prolonged bed rest due to hip fracture. Decreased mobility. New onset mild dyspnea. Diminished breath sounds at left base. Low-grade fever.",
            "Mucus plug suspected. History of asthma. Sudden onset shortness of breath. Wheezing noted. Peak flow reduced from baseline.",
        ]
    }

    return np.random.choice(templates[condition])


def main(args):
    """Generate synthetic dataset."""
    print("="*70)
    print("Generating Synthetic Medical Dataset")
    print("="*70)
    print(f"\nSamples: {args.samples}")
    print(f"Output: {args.output_dir}\n")

    # Create output directory
    output_dir = Path(args.output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    # Conditions
    conditions = ["Normal", "Pneumonia", "Effusion", "Cardiomegaly", "Atelectasis"]

    # Generate samples
    records = []
    for i in tqdm(range(args.samples), desc="Generating"):
        # Random condition (slightly imbalanced for realism)
        condition = np.random.choice(
            conditions,
            p=[0.35, 0.20, 0.15, 0.15, 0.15]  # Normal is more common
        )

        # Generate image
        image = generate_xray_image(condition, i)
        image_filename = f"sample_{i:04d}.png"
        image.save(images_dir / image_filename)

        # Generate notes
        notes = generate_clinical_notes(condition)

        # Random split
        split = np.random.choice(["train", "val", "test"], p=[0.7, 0.15, 0.15])

        records.append({
            "image_id": f"sample_{i:04d}",
            "image_path": f"images/{image_filename}",
            "condition": condition,
            "clinical_notes": notes,
            "split": split
        })

    # Save metadata
    df = pd.DataFrame(records)
    df.to_csv(output_dir / "metadata.csv", index=False)

    # Print summary
    print("\n" + "="*70)
    print("✅ Dataset Generated Successfully!")
    print("="*70)
    print(f"\nTotal samples: {len(df)}")
    print(f"Images saved to: {images_dir}")
    print(f"Metadata saved to: {output_dir / 'metadata.csv'}")

    print("\nCondition distribution:")
    print(df["condition"].value_counts().to_string())

    print("\nSplit distribution:")
    print(df["split"].value_counts().to_string())

    print("\nNext steps:")
    print("  1. Train model: python medvision/training/train.py --data_dir data/synthetic")
    print("  2. Run demo: streamlit run ui/streamlit_app.py")
    print("="*70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic medical data")
    parser.add_argument("--samples", type=int, default=100, help="Number of samples")
    parser.add_argument("--output_dir", type=str, default="data/synthetic", help="Output directory")
    args = parser.parse_args()

    main(args)
