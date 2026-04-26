import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor

def create_presentation():
    # Create a new presentation object
    prs = Presentation()

    # Define slide layouts
    title_slide_layout = prs.slide_layouts[0]
    bullet_slide_layout = prs.slide_layouts[1]
    
    # Optional: Set slide dimensions to widescreen (16:9)
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    def add_slide(title, bullet_points):
        slide = prs.slides.add_slide(bullet_slide_layout)
        shapes = slide.shapes
        
        title_shape = shapes.title
        body_shape = shapes.placeholders[1]
        
        title_shape.text = title
        
        tf = body_shape.text_frame
        for i, point in enumerate(bullet_points):
            if i == 0:
                p = tf.paragraphs[0]
                p.text = point
            else:
                p = tf.add_paragraph()
                p.text = point
            # p.level = 0
            
    # --- Slide 1: Title Slide ---
    slide = prs.slides.add_slide(title_slide_layout)
    title = slide.shapes.title
    subtitle = slide.placeholders[1]
    
    title.text = "DrowsiGuard AI"
    subtitle.text = ("A Robust Driver Drowsiness Detection System\n\n"
                     "Harsh Chaudhary & Ashwinder Singh\n"
                     "Guided by: Amit Chauhan\n"
                     "Bennett University")

    # --- Slide 2: The Problem ---
    add_slide(
        "The Problem with Current Systems",
        [
            "Drowsy driving causes thousands of accidents every year.",
            "Most current detection systems only track the driver's eyes.",
            "They fail completely when the driver wears sunglasses.",
            "They also struggle at night or when headlights cause glare.",
            "We need a system that works in real-world conditions."
        ]
    )

    # --- Slide 3: Our Solution ---
    add_slide(
        "Our Solution: A Multi-Modal Approach",
        [
            "Instead of only looking at the eyes, we look at the bigger picture.",
            "DrowsiGuard AI uses three independent checks:",
            "1. Overall Facial Expressions (General Fatigue)",
            "2. Yawning Detection (Mouth Tracking)",
            "3. Head Nod Detection (Microsleeps)",
            "If one check fails (like hidden eyes), the others keep working."
        ]
    )

    # --- Slide 4: Check 1 - Facial Analysis ---
    add_slide(
        "Check 1: Overall Facial Analysis",
        [
            "Uses a simplified AI model to look at the entire face.",
            "Detects signs of tiredness like facial tension and posture.",
            "Doesn't rely on finding specific eye corners.",
            "Continues to work even if the driver is wearing dark glasses or a hat."
        ]
    )

    # --- Slide 5: Check 2 - Yawning Detection ---
    add_slide(
        "Check 2: Yawning Detection",
        [
            "Tracks the shape of the driver's mouth.",
            "Calculates how wide the mouth opens over time.",
            "Very reliable because the mouth is usually clearly visible.",
            "Filters out talking or singing to avoid false alarms."
        ]
    )

    # --- Slide 6: Check 3 - Head Nod Detection ---
    add_slide(
        "Check 3: Head Nod Detection",
        [
            "Tracks the 3D position of the driver's head.",
            "Monitors the tilt angle of the head.",
            "A sudden drop in head position indicates a dangerous 'microsleep'.",
            "Vital for detecting when a driver actually falls asleep at the wheel."
        ]
    )

    # --- Slide 7: Making the Final Decision ---
    add_slide(
        "Combining the Results (Sensor Fusion)",
        [
            "The system combines all three checks to make a final decision.",
            "This prevents false alarms. For example:",
            "- If the driver is singing, their mouth opens, but their head is up.",
            "- The system knows they are awake.",
            "Only triggers an alarm when multiple signs point to genuine drowsiness."
        ]
    )

    # --- Slide 8: Testing & Results ---
    add_slide(
        "Testing and Performance",
        [
            "Tested on a wide variety of videos (different lighting, with and without sunglasses).",
            "Achieved high accuracy (over 88%) in identifying drowsy states.",
            "Very fast: Runs at 30 frames per second on a standard laptop.",
            "Does not require expensive hardware or special graphics cards."
        ]
    )

    # --- Slide 9: The User Dashboard ---
    add_slide(
        "Live Monitoring Dashboard",
        [
            "Includes a clean, modern web-based interface.",
            "Shows the live camera feed.",
            "Displays real-time status bars for Face, Yawn, and Nod levels.",
            "Provides immediate visual and audio warnings when danger is detected."
        ]
    )

    # --- Slide 10: Conclusion ---
    add_slide(
        "Conclusion",
        [
            "Created a highly reliable, low-cost safety system.",
            "Successfully solved the 'sunglass problem' that breaks older systems.",
            "Ready for integration into standard dashcams or vehicle systems.",
            "Future updates could include night-vision support."
        ]
    )

    # --- Slide 11: Q&A ---
    slide = prs.slides.add_slide(title_slide_layout)
    title = slide.shapes.title
    subtitle = slide.placeholders[1]
    title.text = "Thank You"
    subtitle.text = "Any Questions?"

    # Save the presentation
    output_path = r"e:\sunglasses\DrowsiGuardAI_Project\docs\DrowsiGuard_AI_Presentation.pptx"
    prs.save(output_path)
    print(f"Presentation saved successfully at: {output_path}")

if __name__ == "__main__":
    create_presentation()
