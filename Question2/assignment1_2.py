import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Configuration for all plots
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

# Data Ingestion
# Create sample student performance dataset
df = pd.read_csv("Question2/StudentsPerformance.csv")

# Preprocessing
print("Dataset shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())

print("\nData types:")
print(df.dtypes)

print("\nBasic statistics:")
print(df[['math score', 'reading score', 'writing score']].describe())

# Create overall average score
df['overall_avg'] = df[['math score', 'reading score', 'writing score']].mean(axis=1)

# V1: Gender boxplots math vs reading
def create_v1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 6))  

    male_math = df[df['gender'] == 'male']['math score']
    female_math = df[df['gender'] == 'female']['math score']
    ax1.boxplot([male_math, female_math], labels=['Male', 'Female'], widths=.1)
    ax1.set_title('Math Scores by Gender', fontsize=12)
    ax1.set_ylabel('Score', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Reading scores by gender
    male_reading = df[df['gender'] == 'male']['reading score']
    female_reading = df[df['gender'] == 'female']['reading score']
    
    ax2.boxplot([male_reading, female_reading], labels=['Male', 'Female'], widths=.1)
    ax2.set_title('Reading Scores by Gender', fontsize=12)
    ax2.set_ylabel('Score', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('V1: Gender Differences in Math vs Reading Scores',
                fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95]) 
    plt.savefig('Question2/v1_gender_boxplots.png', dpi=300)
    plt.show()
    

    

# V2: Test prep impact on math
def create_v2():
    plt.figure(figsize=(8, 6))
    
    # Group data
    prep_groups = df.groupby('test preparation course')['math score']
    completed_scores = prep_groups.get_group('completed')
    none_scores = prep_groups.get_group('none')
    
    # Create bar chart
    categories = ['Completed', 'None']
    means = [completed_scores.mean(), none_scores.mean()]
    stds = [completed_scores.std(), none_scores.std()]
    
    bars = plt.bar(categories, means, yerr=stds, capsize=10, alpha=0.7, 
                   color=['#2E8B57', '#CD5C5C'])
    
    plt.ylabel('Math Score')
    plt.title('V2: Math Score by Test Preparation Course Completion')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, mean in zip(bars, means):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{mean:.1f}', ha='center', va='bottom', fontweight='bold')
    
    plt.savefig('Question2/v2_test_prep_math.png', dpi=300, bbox_inches='tight')
    plt.show()
    



# V3: Lunch type and average performance
def create_v3():
    plt.figure(figsize=(8, 6))
    
    # Calculate means by lunch type
    lunch_means = df.groupby('lunch')['overall_avg'].mean()
    
    # Create grouped bar chart
    bars = plt.bar(['Standard', 'Free/Reduced'], lunch_means.values, 
                   color=['#4169E1', '#FFA500'], alpha=0.7)
    
    plt.ylabel('Average Score (Math, Reading, Writing)', fontsize=7)
    plt.ylim(0, 90)
    plt.title('V3: Average Performance by Lunch Type', pad=10)
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, mean in zip(bars, lunch_means.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + .5, 
                f'{mean:.1f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    plt.savefig('Question2/v3_lunch_performance.png', dpi=300, bbox_inches='tight')
    plt.show()
    

 
# V4: Subject correlations
def create_v4():
    plt.figure(figsize=(8, 6))
    
    # Calculate correlation matrix
    corr_matrix = df[['math score', 'reading score', 'writing score']].corr()
    
    # Create heatmap using imshow
    im = plt.imshow(corr_matrix.values, cmap='coolwarm', vmin=0, vmax=1)
    
    # Set ticks and labels
    subjects = ['Math', 'Reading', 'Writing']
    plt.xticks(range(3), subjects)
    plt.yticks(range(3), subjects)
    
    # Add correlation values as text
    for i in range(3):
        for j in range(3):
            plt.text(j, i, f'{corr_matrix.iloc[i, j]:.3f}', 
                    ha='center', va='center', fontweight='bold', fontsize=12,
                    color='white' if abs(corr_matrix.iloc[i, j]) > 0.5 else 'black')
    
    plt.colorbar(im, label='Correlation Coefficient')
    plt.title('V4: Correlation Heatmap of Subject Scores')
    
    plt.savefig('Question2/v4_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()
    

    

# V5: Math vs reading with trend lines by test prep
def create_v5():
    plt.figure(figsize=(8, 6))
    
    # Separate groups
    completed = df[df['test preparation course'] == 'completed']
    none = df[df['test preparation course'] == 'none']
    
    # Create scatter plot
    plt.scatter(completed['reading score'], completed['math score'], 
                alpha=0.6, label=f'Completed (n={len(completed)})', color='green')
    plt.scatter(none['reading score'], none['math score'], 
                alpha=0.6, label=f'None (n={len(none)})', color='red')
    
    # Calculate trend lines using linear regression
    def fit_trendline(x, y):
        coeffs = np.polyfit(x, y, 1)
        return np.poly1d(coeffs)
    
    trend_completed = fit_trendline(completed['reading score'], completed['math score'])
    trend_none = fit_trendline(none['reading score'], none['math score'])
    
    # Plot trend lines
    x_range = np.linspace(df['reading score'].min(), df['reading score'].max(), 100)
    plt.plot(x_range, trend_completed(x_range), 'g-', linewidth=2, label='Completed trend')
    plt.plot(x_range, trend_none(x_range), 'r-', linewidth=2, label='None trend')
    
    plt.xlabel('Reading Score')
    plt.ylabel('Math Score')
    plt.title('V5: Math vs Reading Scores by Test Preparation')
    plt.legend(fontsize=5)
    plt.grid(True, alpha=0.3)
    
    plt.savefig('Question2/v5_math_reading_trends.png', dpi=300, bbox_inches='tight')
    plt.show()
    

report_md = """
Students Performance Analysis

V1 – Gender differences in math vs reading
    -The gender comparison reveals a clear but opposite pattern for math and reading scores. 
    -Male students achieve an average math score of 68.7 which is about 5.1 points higher than the female average of 63.6. 
    -In contrast, females earn a mean reading score of 72.6 outpacing males by roughly 7.1 points. 
    -Both genders show similar spreads and interquartile ranges, indicating that the variability of scores is fairly consistent across groups. 
    -The median lines suggest typical performance levels are also well separated between genders in each subject. 
    -These results highlight that males have a modest advantage in quantitative reasoning, while females show a stronger advantage in verbal comprehension. 
    -Such differences align with many educational studies and suggest that tailored support may help balance achievement across subjects.

V2 – Test preparation and math performance
    -Students who completed the test preparation course performed noticeably better in math, averaging 69.7 compared to 64.1 for those with no prep. 
    -This difference of about 5.6 points is meaningful, especially when considering that it represents nearly half a grade level of improvement. 
    -The standard deviation is similar between groups, so the gain is not merely due to outliers or higher variability. 
    -Completing the prep course likely provided additional practice, structured review, or confidence that helped raise math performance. 
    -Because the effect appears consistent across the entire distribution of scores, the benefit seems broadly applicable rather than limited to a small subset of students. 
    -Educational planners may view these results as evidence that investing in test preparation programs can yield measurable improvements in quantitative outcomes.

V3 – Lunch type and overall performance
    Average performance varies strongly by lunch type, which serves as a proxy for socioeconomic status. 
    -Students receiving a standard lunch reach an overall mean of 70.8 across math, reading, and writing, while those on free or reduced lunch average only 62.2. 
    -This sizeable gap of about 8.6 points reflects differences in resources and opportunities that often accompany family income levels. 
    -The consistency of the gap across all three subjects indicates a general academic disadvantage rather than a subject-specific weakness. 
    -Such disparities suggest that economic conditions can influence both learning environments and test outcomes. 
    -Addressing these factors might involve targeted tutoring, nutrition programs, or additional academic support for economically disadvantaged students.

V4 – Correlations among subjects
    -The three tested subjects are strongly positively related to one another. 
    -Math and reading scores have a correlation of 0.818 math and writing 0.803, and reading and writing an exceptionally high 0.955. 
    -These values show that students who excel in one subject tend to excel in the others, reflecting a shared set of underlying skills or study habits. 
    -The particularly strong link between reading and writing is expected, as both depend on language comprehension and expression. 
    -The moderately high correlations with math suggest that general cognitive ability and study discipline contribute to performance across different domains. 
    -These relationships imply that interventions aimed at improving one area, such as reading comprehension, may produce positive spillover effects in other subjects as well.

V5 – Math vs reading by test preparation
    -When comparing math and reading scores directly, a strong positive relationship is evident for both test preparation groups. 
    -Students who completed the prep course show a math–reading correlation of 0.793, while those with no prep display a similar value of 0.820. 
    -Despite similar relationship strength, the prep group consistently achieves higher math scores at equivalent reading levels. 
    -This indicates that the course provides an upward shift in math performance without fundamentally changing the structure of the math–reading relationship.     
    -In practical terms, test preparation boosts absolute performance but does not alter the way reading ability predicts math outcomes. 
    -Such findings reinforce the idea that targeted preparation can deliver measurable benefits while preserving natural aptitude patterns across subjects.
"""


with open("question2/reports/reports.md", "w", encoding="utf-8") as f:
    f.write(report_md)

print("File 'reports.md' has been created.")
# Execute all visualizations
print("STUDENT PERFORMANCE ANALYSIS REPORT")
print("=" * 50)
print("Dataset Overview:")
print(f"Total students: {len(df)}")
print(f"Gender distribution: {df['gender'].value_counts().to_dict()}")
print(f"Test prep completion: {df['test preparation course'].value_counts().to_dict()}")
print(f"Lunch type distribution: {df['lunch'].value_counts().to_dict()}")
print()

create_v1()
create_v2()
create_v3()
create_v4()
create_v5()

print("ANALYSIS COMPLETE: All visualizations generated and saved as PNG files.")