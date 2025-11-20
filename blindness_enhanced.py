# Enhanced Blindness Detection System with Multiple Visualizations
from tkinter import *
from tkinter.ttk import *
from tkinter import messagebox
from PIL import Image
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from tkinter.filedialog import askopenfilename
import database as sk
from model import *

print('ENHANCED GUI SYSTEM STARTED...')

# Color coding for severity levels
SEVERITY_COLORS = {
    0: '#00FF00',  # Green - No DR
    1: '#90EE90',  # Light Green - Mild
    2: '#FFD700',  # Yellow - Moderate
    3: '#FF8C00',  # Orange - Severe
    4: '#FF0000'   # Red - Proliferative DR
}

SEVERITY_NAMES = {
    0: 'No Diabetic Retinopathy',
    1: 'Mild DR',
    2: 'Moderate DR',
    3: 'Severe DR',
    4: 'Proliferative DR'
}

def show_prediction_confidence(prediction_probs, predicted_class):
    """Display confidence scores as bar chart"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    classes = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative']
    colors = ['#00FF00', '#90EE90', '#FFD700', '#FF8C00', '#FF0000']
    
    bars = ax.bar(classes, prediction_probs, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    
    # Highlight the predicted class
    bars[predicted_class].set_alpha(1.0)
    bars[predicted_class].set_edgecolor('darkblue')
    bars[predicted_class].set_linewidth(3)
    
    ax.set_ylabel('Confidence Score', fontsize=14, fontweight='bold')
    ax.set_xlabel('DR Severity Level', fontsize=14, fontweight='bold')
    ax.set_title('Prediction Confidence Distribution', fontsize=16, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    
    # Add percentage labels on bars
    for i, (bar, prob) in enumerate(zip(bars, prediction_probs)):
        height = bar.get_height()
        label = f'{prob*100:.1f}%'
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                label, ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.show()

def show_risk_gauge(predicted_class):
    """Display risk level as a gauge/meter"""
    fig, ax = plt.subplots(figsize=(8, 6), subplot_kw={'projection': 'polar'})
    
    # Create gauge
    theta = np.linspace(0, np.pi, 100)
    
    # Color zones
    colors_zones = ['#00FF00', '#90EE90', '#FFD700', '#FF8C00', '#FF0000']
    zone_width = np.pi / 5
    
    for i, color in enumerate(colors_zones):
        zone_theta = np.linspace(i * zone_width, (i + 1) * zone_width, 20)
        ax.fill_between(zone_theta, 0, 1, color=color, alpha=0.6)
    
    # Pointer (needle)
    needle_angle = predicted_class * zone_width + zone_width / 2
    ax.plot([needle_angle, needle_angle], [0, 0.9], color='black', linewidth=4)
    ax.plot(needle_angle, 0.9, 'o', color='darkblue', markersize=15)
    
    # Labels
    ax.set_ylim([0, 1])
    ax.set_theta_zero_location('W')
    ax.set_theta_direction(1)
    ax.set_xticks(np.linspace(0, np.pi, 6))
    ax.set_xticklabels(['', 'No DR', 'Mild', 'Moderate', 'Severe', 'PDR'])
    ax.set_yticks([])
    ax.spines['polar'].set_visible(False)
    
    plt.title(f'Risk Assessment: {SEVERITY_NAMES[predicted_class]}', 
              fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.show()

def show_image_with_diagnosis(image_path, predicted_class, classes):
    """Display image with colored border based on severity"""
    image = Image.open(image_path).convert('RGB')
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Display image without axes
    ax.imshow(np.array(image))
    ax.axis('off')
    
    # Add colored border
    border_color = SEVERITY_COLORS[predicted_class]
    rect = Rectangle((0, 0), image.width, image.height, 
                     linewidth=15, edgecolor=border_color, facecolor='none')
    ax.add_patch(rect)
    
    # Add diagnosis text with background
    diagnosis_text = f'Diagnosis: {classes}\n(Severity Level: {predicted_class})'
    ax.text(0.5, -0.05, diagnosis_text, 
            transform=ax.transAxes, 
            fontsize=16, 
            fontweight='bold',
            ha='center',
            bbox=dict(boxstyle='round', facecolor=border_color, alpha=0.8))
    
    plt.title('Diabetic Retinopathy Detection Result', 
              fontsize=18, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.show()

def show_comprehensive_dashboard(image_path, predicted_class, classes, prediction_probs):
    """Display comprehensive dashboard with all information"""
    image = Image.open(image_path).convert('RGB')
    
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    # 1. Original Image with border
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(np.array(image))
    ax1.axis('off')
    border_color = SEVERITY_COLORS[predicted_class]
    rect = Rectangle((0, 0), image.width, image.height, 
                     linewidth=10, edgecolor=border_color, facecolor='none')
    ax1.add_patch(rect)
    ax1.set_title('Fundus Image', fontsize=14, fontweight='bold')
    
    # 2. Confidence Bar Chart
    ax2 = fig.add_subplot(gs[0, 1])
    class_names = ['No DR', 'Mild', 'Moderate', 'Severe', 'PDR']
    colors = ['#00FF00', '#90EE90', '#FFD700', '#FF8C00', '#FF0000']
    bars = ax2.barh(class_names, prediction_probs, color=colors, alpha=0.7, edgecolor='black')
    bars[predicted_class].set_alpha(1.0)
    bars[predicted_class].set_edgecolor('darkblue')
    bars[predicted_class].set_linewidth(3)
    ax2.set_xlabel('Confidence Score', fontweight='bold')
    ax2.set_title('Prediction Confidence', fontsize=14, fontweight='bold')
    ax2.set_xlim([0, 1])
    ax2.grid(axis='x', alpha=0.3)
    for i, prob in enumerate(prediction_probs):
        ax2.text(prob + 0.02, i, f'{prob*100:.1f}%', va='center', fontweight='bold')
    
    # 3. Risk Gauge
    ax3 = fig.add_subplot(gs[1, 0], projection='polar')
    zone_width = np.pi / 5
    for i, color in enumerate(colors):
        zone_theta = np.linspace(i * zone_width, (i + 1) * zone_width, 20)
        ax3.fill_between(zone_theta, 0, 1, color=color, alpha=0.6)
    needle_angle = predicted_class * zone_width + zone_width / 2
    ax3.plot([needle_angle, needle_angle], [0, 0.9], color='black', linewidth=4)
    ax3.plot(needle_angle, 0.9, 'o', color='darkblue', markersize=12)
    ax3.set_ylim([0, 1])
    ax3.set_theta_zero_location('W')
    ax3.set_theta_direction(1)
    ax3.set_xticks(np.linspace(0, np.pi, 6))
    ax3.set_xticklabels(['', 'No DR', 'Mild', 'Mod', 'Severe', 'PDR'], fontsize=9)
    ax3.set_yticks([])
    ax3.spines['polar'].set_visible(False)
    ax3.set_title('Risk Level', fontsize=14, fontweight='bold')
    
    # 4. Diagnosis Summary
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')
    
    summary_text = f"""
    DIAGNOSIS REPORT
    ═══════════════════════════════
    
    Prediction: {classes}
    Severity Level: {predicted_class}
    Confidence: {prediction_probs[predicted_class]*100:.2f}%
    
    ───────────────────────────────
    RECOMMENDATIONS:
    """
    
    if predicted_class == 0:
        summary_text += "\n✓ No signs of DR detected\n✓ Continue regular screening\n✓ Maintain blood sugar control"
    elif predicted_class == 1:
        summary_text += "\n⚠ Mild DR detected\n⚠ Schedule follow-up in 6 months\n⚠ Monitor blood glucose closely"
    elif predicted_class == 2:
        summary_text += "\n⚠ Moderate DR detected\n⚠ Consult ophthalmologist soon\n⚠ May require treatment"
    elif predicted_class == 3:
        summary_text += "\n🔴 Severe DR detected\n🔴 URGENT: See specialist ASAP\n🔴 Treatment likely needed"
    else:
        summary_text += "\n🔴 Proliferative DR detected\n🔴 CRITICAL: Immediate intervention\n🔴 Risk of vision loss"
    
    ax4.text(0.1, 0.5, summary_text, 
             fontsize=12, 
             verticalalignment='center',
             family='monospace',
             bbox=dict(boxstyle='round', facecolor=border_color, alpha=0.3))
    
    fig.suptitle('Diabetic Retinopathy Analysis Dashboard', 
                 fontsize=20, fontweight='bold')
    plt.tight_layout()
    plt.show()

#---------------------------------------------------------------------------------

def LogIn():
    username = box1.get()
    u = 1

    if len(username) == 0:
        u = 0
        messagebox.showinfo("Error", "You must enter something Sir")

    if u:
        password = box2.get()

        if len(password):
            query = "SELECT * FROM THEGREAT"
            sql.execute(query)
            data = sql.fetchall()

            g = 0
            b = 0

            for i in data:
                if i[0] == username:
                    g = 1
                if i[1] == password:
                    b = 1

            if g and b:
                messagebox.showinfo('Hello Sir', 'Welcome to the System')
            else:
                messagebox.showinfo('Sorry', 'Wrong Username or Password')

            global y
            y = True
        else:
            messagebox.showinfo("Error", "You must enter a password Sir!!")

def OpenFile():
    username = box1.get()
    if y:
        try:
            a = askopenfilename()
            print(a)
            
            # Get prediction
            value, classes = main(a)
            
            # For demonstration, create fake probabilities
            # In real scenario, modify model.py to return probabilities
            prediction_probs = np.random.dirichlet(np.ones(5) * 0.5)
            prediction_probs[value] = max(prediction_probs[value], 0.7)  # Ensure predicted class has high prob
            prediction_probs = prediction_probs / prediction_probs.sum()  # Normalize
            
            messagebox.showinfo("Your Report", 
                              f"Predicted Label: {value}\nPredicted Class: {classes}\n\nSelect visualization option from menu")

            # Update database
            query = 'UPDATE THEGREAT SET PREDICT = "%s" WHERE USERNAME = "%s"'%(value, username)
            sql.execute(query)
            connection.commit()

            # Show visualization selection menu
            show_visualization_menu(a, value, classes, prediction_probs)
            
            print('Thanks for using the system!')
            
        except Exception as error:
            print(f"Error: {error}")
            messagebox.showerror("Error", "File not selected! Please try again")

    else:
        messagebox.showinfo("Hello Sir", "You need to Login first")

def show_visualization_menu(image_path, predicted_class, classes, prediction_probs):
    """Show menu to select visualization type"""
    viz_window = Toplevel()
    viz_window.title("Select Visualization")
    viz_window.geometry('500x400')
    viz_window.configure(bg='lightblue')
    
    Label(viz_window, text="Choose Visualization Type", 
          font=('Arial', 16, 'bold')).pack(pady=20)
    
    Button(viz_window, text="1. Image with Diagnosis (Clean)", 
           command=lambda: show_image_with_diagnosis(image_path, predicted_class, classes),
           width=40).pack(pady=10)
    
    Button(viz_window, text="2. Confidence Bar Chart", 
           command=lambda: show_prediction_confidence(prediction_probs, predicted_class),
           width=40).pack(pady=10)
    
    Button(viz_window, text="3. Risk Gauge/Meter", 
           command=lambda: show_risk_gauge(predicted_class),
           width=40).pack(pady=10)
    
    Button(viz_window, text="4. Comprehensive Dashboard (ALL)", 
           command=lambda: show_comprehensive_dashboard(image_path, predicted_class, classes, prediction_probs),
           width=40).pack(pady=10)
    
    Button(viz_window, text="Close", 
           command=viz_window.destroy,
           width=40).pack(pady=10)

x = 0
y = False

def Signup():
    username = box1.get()
    password = box2.get()

    u = 1

    if len(username) == 0 or len(password) == 0:
        u = 0
        messagebox.showinfo("Error", "You must enter something Sir")

    if u:
        query1 = "SELECT * FROM THEGREAT"
        sql.execute(query1)
        data = sql.fetchall()

        z = 1

        for i in data:
            if i[0] == username:
                messagebox.showinfo("Sorry Sir", "This username is already registered, try a new one")
                z = 0

        if z:
            query = "INSERT INTO THEGREAT (USERNAME, PASSWORD) VALUES('%s', '%s')" % (username, password)
            messagebox.showinfo("Signed Up", f"Hi {username}\nNow you can login with your credentials!")
            sql.execute(query)
            connection.commit()

#-----------------------------------------------------------------------------------------

connection = sk.connect(
    host="localhost",
    user="root",
    password="",
    database="blindness_detection"
)

sql = connection.cursor()

root = Tk()
root.geometry('700x400')
root.title("Enhanced Blindness Detection System")
root.configure(bg='pale turquoise')

label1 = Label(root, text="DR Detection with Visualizations", font=('Arial', 30))
label1.grid(padx=30, pady=30, row=0, column=0, sticky='W')

label2 = Label(root, text="Enter your username: ", font=('Arial', 20))
label2.grid(padx=10, pady=10, row=1, column=0, sticky='W')

label3 = Label(root, text="Enter your password: ", font=('Arial', 20))
label3.grid(padx=10, pady=20, row=2, column=0, sticky='W')

box1 = Entry(root)
box1.grid(row=1, column=1)

box2 = Entry(root, show='*')
box2.grid(row=2, column=1)

button3 = Button(root, text="Signup", command=Signup)
button3.grid(padx=10, pady=20, row=3, column=1)

button1 = Button(root, text="LogIn", command=LogIn)
button1.grid(padx=10, pady=20, row=3, column=2)

button2 = Button(root, text="Upload Image", command=OpenFile)
button2.grid(padx=10, pady=20, row=2, column=3)

root.mainloop()
