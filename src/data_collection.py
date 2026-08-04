# =============================================================================
# IICT Summer Internship Project
# AI-Driven Phishing Email Detection Using NLP
# Module: data_collection.py — Dataset Generation & Loading
# =============================================================================

"""
Data Collection Module
-----------------------
Generates a realistic synthetic phishing email dataset for training
and evaluation. The dataset contains both phishing and legitimate
email samples with realistic text patterns, sender addresses, and URLs.

The synthetic approach ensures the project runs out-of-the-box without
needing external API keys or manual dataset downloads.
"""

import os
import random
import pandas as pd
import numpy as np


# -------------------------------------------------------------------------
# Phishing email templates — mimic real-world phishing patterns
# -------------------------------------------------------------------------

PHISHING_SUBJECTS = [
    "Urgent: Your account has been compromised",
    "Action Required: Verify your identity immediately",
    "Your password will expire in 24 hours",
    "Unusual sign-in activity detected on your account",
    "You have won a $1,000 gift card!",
    "Important: Update your payment information",
    "Your account will be suspended",
    "Confirm your identity to avoid account closure",
    "Security Alert: Unauthorized access detected",
    "Limited time offer - Act now!",
    "Your package delivery failed - Update address",
    "Tax refund notification - Claim now",
    "Invoice #INV-29481 attached - Payment overdue",
    "HR Department: Salary revision notice",
    "IT Support: System upgrade required",
    "Banking Alert: Suspicious transaction detected",
    "Congratulations! You've been selected",
    "Verify your email to continue using services",
    "Warning: Account locked due to suspicious activity",
    "Free iPhone 15 - Click to claim your prize",
]

PHISHING_BODIES = [
    """Dear Customer,

We have detected unusual activity on your account. Your account has been temporarily
limited. Please <a href="http://secure-login.fake-bank.xyz/verify">click here</a> to
verify your identity and restore full access to your account.

If you do not verify within 24 hours, your account will be permanently suspended.

Regards,
Security Team""",

    """URGENT NOTICE

Your password is about to expire. To avoid losing access to your email and all
associated services, please update your password immediately by visiting:
http://password-reset.account-service.tk/update

Do not ignore this message. Failure to act will result in account deactivation.

IT Support Department""",

    """Dear Valued User,

We noticed a sign-in attempt from an unrecognized device:
- Location: Lagos, Nigeria
- Device: Unknown
- Time: 3:42 AM

If this wasn't you, please secure your account now:
<a href="http://myaccount-secure.phishing-site.ml/login">Secure My Account</a>

Microsoft Security Team""",

    """Congratulations!!!

You have been selected as the winner of our monthly sweepstakes! You have won
$10,000 USD. To claim your prize, please provide your full name, address, and
bank account details by replying to this email or visiting:
http://prize-claim.winner-notification.ga/claim

This offer expires in 48 hours!

Prize Committee""",

    """Dear Account Holder,

Your recent transaction of $3,499.99 has been flagged for review. If you did not
authorize this transaction, please click the link below to dispute it immediately:

http://banking-secure.dispute-center.cf/transaction

Failure to respond within 12 hours will result in the transaction being processed.

Bank Fraud Department""",

    """Important Notice from PayPal

We've limited your account due to a policy violation. To restore your account,
please verify your information by clicking below:

<a href="http://paypal-verify.secure-login.tk/restore">Restore Account Access</a>

If you don't complete verification within 3 days, your account and funds will
be permanently frozen.

PayPal Security""",

    """Dear Employee,

The HR department has processed a salary revision for your position. To view
your updated compensation details and confirm acceptance, please log in to
the employee portal:

http://hr-portal.company-internal.ml/salary-update

Please complete this within 24 hours.

Human Resources""",

    """DELIVERY NOTIFICATION

Your package (Tracking: #US94827163) could not be delivered due to an incomplete
address. Please update your shipping information to receive your package:

<a href="http://usps-tracking.delivery-update.ga/redelivery">Update Address</a>

If not updated within 48 hours, your package will be returned to sender.

USPS Delivery Team""",

    """Tax Refund Notification

Dear Taxpayer,

After reviewing your tax return, we have determined you are eligible for a
refund of $2,847.00. To claim your refund, please fill out the secure form:

http://irs-refund.tax-portal.tk/claim-refund

You must submit your claim within 5 business days.

Internal Revenue Service""",

    """IT SUPPORT ALERT

Your computer has been identified as running outdated security software.
To protect against the latest threats, please download and install the
required update immediately:

http://it-update.company-secure.ml/download-patch

WARNING: Systems not updated by Friday will be disconnected from the network.

IT Security Department""",

    """Dear User,

Your iCloud storage is 99% full. Photos and documents will no longer sync.
Upgrade your storage plan for FREE by verifying your Apple ID:

<a href="http://apple-id.icloud-verify.cf/upgrade">Upgrade Now</a>

Apple Support""",

    """ACCOUNT VERIFICATION REQUIRED

Your Netflix subscription payment failed. Update your billing information
to avoid service interruption:

http://netflix-billing.account-update.tk/payment

Your account will be cancelled if payment is not received within 24 hours.

Netflix Billing Department""",

    """Dear Sir/Madam,

I am Prince Adebayo from Nigeria. I have $15,000,000 USD that I need to
transfer out of the country. I need your help and will give you 30% of
the total amount. Please reply with your bank details urgently.

Best Regards,
Prince Adebayo""",

    """Security Alert!

We detected that someone tried to access your Google account from a new device.

Location: Unknown
Time: Just now

Was this you? If not, your account may be compromised. Take action now:
<a href="http://google-security.account-alert.ga/verify">Verify Identity</a>

Google Security Team""",

    """Dear Customer,

Your Amazon order #112-7389261-9283746 has a problem with the payment method.
Please update your payment information to avoid order cancellation:

http://amazon-orders.payment-update.ml/fix-payment

Amazon Customer Service""",
]

PHISHING_SENDERS = [
    "security@account-verify.tk", "support@paypa1.com", "noreply@amaz0n-alert.ml",
    "admin@google-security.cf", "helpdesk@microsoft-update.ga",
    "billing@netf1ix-support.tk", "service@bank-secure.ml",
    "info@prize-winner.ga", "hr@company-portal.cf", "it-support@system-update.tk",
    "delivery@usps-tracking.ga", "tax-refund@irs-portal.ml",
    "verification@apple-id.cf", "alert@facebook-security.tk",
    "no-reply@linkedin-verify.ga", "support@dropbox-share.ml",
    "admin@office365-login.cf", "service@whatsapp-verify.tk",
    "billing@spotify-premium.ga", "security@twitter-alert.ml",
]

# -------------------------------------------------------------------------
# Legitimate email templates — mimic normal business/personal emails
# -------------------------------------------------------------------------

LEGITIMATE_SUBJECTS = [
    "Meeting scheduled for tomorrow at 10 AM",
    "Quarterly report — Q2 2025 results",
    "Project update: Sprint 5 completed",
    "Team lunch this Friday",
    "Re: Design review feedback",
    "Welcome aboard! Your onboarding guide",
    "Monthly newsletter — July 2025",
    "Invitation: Annual company retreat",
    "Your order has been shipped",
    "Receipt for your recent purchase",
    "Weekly standup notes — July 28",
    "New blog post published",
    "Reminder: Doctor's appointment on Monday",
    "Thank you for your application",
    "Feedback on your presentation",
    "Conference registration confirmed",
    "Updated project timeline",
    "Happy Birthday wishes!",
    "Book recommendation for the team",
    "Vacation approval request",
]

LEGITIMATE_BODIES = [
    """Hi Team,

I wanted to share the Q2 results with everyone. We exceeded our targets by 12%
this quarter, which is a fantastic achievement. Please find the detailed report
attached.

Key highlights:
- Revenue grew 15% quarter-over-quarter
- Customer satisfaction scores improved to 4.7/5
- We onboarded 3 new enterprise clients

Let's discuss the Q3 strategy in our next team meeting.

Best regards,
Sarah Johnson
VP of Sales""",

    """Hello everyone,

Just a reminder that our team lunch is scheduled for this Friday at 12:30 PM
at the Italian restaurant downtown (Olive Garden, 123 Main Street).

Please let me know if you have any dietary restrictions so I can inform the
restaurant in advance.

Looking forward to seeing you all there!

Cheers,
Mike""",

    """Dear Applicant,

Thank you for submitting your application for the Software Engineer position
at TechCorp Inc. We have received your resume and will review it shortly.

Our hiring process typically takes 2-3 weeks. If your qualifications match
our requirements, we will reach out to schedule an interview.

In the meantime, feel free to explore our company culture at www.techcorp.com/careers

Best regards,
Jennifer Williams
HR Manager, TechCorp Inc.""",

    """Hi David,

Great presentation today! I wanted to share some feedback:

1. The market analysis section was very thorough and well-researched
2. The financial projections could use more detail on assumptions
3. The competitive landscape slide was excellent

Overall, really strong work. Let's refine the financial section before
the board meeting next week.

Thanks,
Lisa""",

    """Hello,

Your order #ORD-2025-78934 has been shipped and is on its way!

Order Details:
- Item: Wireless Bluetooth Headphones
- Quantity: 1
- Total: $79.99

Tracking Number: 1Z999AA10123456784
Estimated Delivery: August 5, 2025

You can track your package at www.ups.com

Thank you for shopping with us!
Customer Service Team""",

    """Dear Team,

Please find below the notes from today's standup meeting:

Completed:
- API integration testing (John)
- UI mockups for dashboard (Priya)
- Database migration script (Alex)

In Progress:
- Authentication module (John) — 80% done
- Mobile responsive design (Priya) — 60% done
- Performance optimization (Alex) — started

Blockers:
- Need access to staging server credentials
- Waiting for design assets from the marketing team

Next meeting: Wednesday 9:30 AM

Best,
Scrum Master""",

    """Hi,

I recently read "Deep Work" by Cal Newport and thought it would be a great
read for our team. The book discusses strategies for focused, distraction-free
work in an increasingly connected world.

Key takeaways:
- Schedule deep work blocks in your calendar
- Quit social media (or at least reduce usage)
- Embrace boredom — don't always reach for your phone

I have a spare copy if anyone wants to borrow it!

Regards,
Tom""",

    """Dear Dr. Patel,

This is a confirmation of your appointment:

Date: Monday, August 4, 2025
Time: 2:30 PM
Doctor: Dr. Ramesh Patel
Location: City Medical Center, Room 204

Please arrive 15 minutes early for registration. Remember to bring your
insurance card and a list of current medications.

If you need to reschedule, please call us at (555) 123-4567 at least
24 hours in advance.

City Medical Center
Front Desk""",

    """Hello Team,

I'm pleased to announce that Sprint 5 has been successfully completed!

Sprint Metrics:
- Story points completed: 42/45 (93%)
- Bugs resolved: 12
- New features delivered: 5
- Code coverage: 87%

Outstanding work everyone! Let's keep this momentum going into Sprint 6.
The sprint planning meeting is scheduled for Monday at 10 AM.

Best,
Project Manager""",

    """Dear Conference Attendee,

Your registration for the International AI & Machine Learning Conference 2025
has been confirmed!

Conference Details:
- Date: September 15-17, 2025
- Venue: Convention Center, San Francisco
- Registration ID: AIML-2025-4829

Your badge will be available for pickup at the registration desk on September 15.
Please bring a photo ID.

We look forward to seeing you there!

Conference Organizing Committee""",

    """Hi everyone,

I wanted to let you know that the updated project timeline has been shared
on our project management tool. Key milestones:

- Phase 1 (Research): Completed ✓
- Phase 2 (Development): Aug 1 - Sep 15
- Phase 3 (Testing): Sep 16 - Oct 1
- Phase 4 (Deployment): Oct 2 - Oct 15

Please review and flag any concerns during our next planning session.

Thanks,
Emily""",

    """Hello,

Thank you for your recent purchase at BookStore Online!

Receipt #REC-2025-56789
Date: July 30, 2025

Items:
1. Introduction to Machine Learning — $45.99
2. Python Data Science Handbook — $39.99
3. Deep Learning with Python — $49.99

Subtotal: $135.97
Tax: $11.56
Total: $147.53

Payment: Visa ending in 4532

Happy reading!
BookStore Online""",

    """Dear Colleague,

I hope this email finds you well. I wanted to follow up on our discussion
about the new marketing campaign. I've put together a brief proposal that
outlines the key strategies and budget allocation.

Please review the attached document and share your thoughts. I'm available
for a call this week if you'd like to discuss in detail.

Best regards,
Amanda Chen
Marketing Director""",

    """Hi Team,

The monthly newsletter for July 2025 has been published! Here's what's inside:

📰 Company Updates
- New office opening in Bangalore
- Employee of the Month: Rajesh Kumar

🎉 Events
- Annual company picnic — August 20
- Hackathon registration open

📊 Industry News
- Latest trends in cloud computing
- AI regulations update

Read the full newsletter on our intranet portal.

Communications Team""",

    """Dear New Employee,

Welcome to DataTech Solutions! We're thrilled to have you on board.

Here's your onboarding schedule for Week 1:
- Monday: Orientation & HR paperwork (9 AM, Room 101)
- Tuesday: IT setup & tools training
- Wednesday: Meet your team & project overview
- Thursday: Company policies & compliance training
- Friday: Lunch with your buddy & team social

Your employee ID is DT-2025-0892. Please use this for building access.

If you have any questions, don't hesitate to reach out!

Best,
Onboarding Team""",
]

LEGITIMATE_SENDERS = [
    "sarah.johnson@techcorp.com", "mike.chen@company.com",
    "hr@techcorp.com", "lisa.wang@company.com",
    "orders@shopstore.com", "scrum.master@company.com",
    "tom.brown@company.com", "appointments@citymedical.com",
    "pm@company.com", "conference@aiml2025.org",
    "emily.davis@company.com", "receipt@bookstoreonline.com",
    "amanda.chen@company.com", "newsletter@datatech.com",
    "onboarding@datatech.com", "john.smith@university.edu",
    "support@github.com", "notifications@linkedin.com",
    "team@slack.com", "billing@aws.amazon.com",
]


def _generate_variation(body, label):
    """
    Add slight random variations to email bodies to create diversity
    in the dataset while maintaining realistic patterns.

    Parameters:
        body (str): Original email body text
        label (str): 'phishing' or 'legitimate'

    Returns:
        str: Modified email body with random variations
    """
    # Random greetings for variation
    greetings = ["", "Hello,\n\n", "Hi,\n\n", "Good day,\n\n"]
    closings_phishing = [
        "\n\nAct immediately to avoid consequences.",
        "\n\nThis is time-sensitive. Respond urgently.",
        "\n\nDo not share this email with anyone.",
        "\n\nYour prompt action is required.",
        "",
    ]
    closings_legit = [
        "\n\nBest regards", "\n\nThanks", "\n\nCheers",
        "\n\nKind regards", "",
    ]

    # Add random greeting
    if random.random() > 0.5:
        body = random.choice(greetings) + body

    # Add random closing
    if random.random() > 0.5:
        if label == "phishing":
            body = body + random.choice(closings_phishing)
        else:
            body = body + random.choice(closings_legit)

    return body


def generate_dataset(num_samples=2000, output_dir="dataset/raw", seed=42):
    """
    Generate a synthetic phishing email dataset with realistic patterns.

    Creates a balanced dataset with phishing and legitimate email samples.
    Each sample includes: subject, body, sender, and label.

    Parameters:
        num_samples (int): Total number of email samples to generate (default: 2000)
        output_dir (str): Directory path to save the CSV file (default: 'dataset/raw')
        seed (int): Random seed for reproducibility (default: 42)

    Returns:
        pd.DataFrame: Generated dataset with columns [subject, body, sender, label]
    """
    random.seed(seed)
    np.random.seed(seed)

    # Split samples: ~50% phishing, ~50% legitimate (slightly imbalanced for realism)
    num_phishing = int(num_samples * 0.45)
    num_legitimate = num_samples - num_phishing

    emails = []

    # ----- Generate phishing emails -----
    print(f"[+] Generating {num_phishing} phishing email samples...")
    for i in range(num_phishing):
        subject = random.choice(PHISHING_SUBJECTS)
        body = random.choice(PHISHING_BODIES)
        sender = random.choice(PHISHING_SENDERS)

        # Add variation to avoid exact duplicates
        body = _generate_variation(body, "phishing")

        # Combine subject and body into full email text
        email_text = f"Subject: {subject}\n\n{body}"

        emails.append({
            "email_text": email_text,
            "subject": subject,
            "body": body,
            "sender": sender,
            "label": "phishing"
        })

    # ----- Generate legitimate emails -----
    print(f"[+] Generating {num_legitimate} legitimate email samples...")
    for i in range(num_legitimate):
        subject = random.choice(LEGITIMATE_SUBJECTS)
        body = random.choice(LEGITIMATE_BODIES)
        sender = random.choice(LEGITIMATE_SENDERS)

        # Add variation
        body = _generate_variation(body, "legitimate")

        email_text = f"Subject: {subject}\n\n{body}"

        emails.append({
            "email_text": email_text,
            "subject": subject,
            "body": body,
            "sender": sender,
            "label": "legitimate"
        })

    # Shuffle the dataset
    random.shuffle(emails)

    # Create DataFrame
    df = pd.DataFrame(emails)

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Save to CSV
    output_path = os.path.join(output_dir, "phishing_emails.csv")
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"[OK] Dataset saved to: {output_path}")
    print(f"    Total samples: {len(df)}")
    print(f"    Phishing: {len(df[df['label'] == 'phishing'])}")
    print(f"    Legitimate: {len(df[df['label'] == 'legitimate'])}")

    return df


def load_dataset(filepath="dataset/raw/phishing_emails.csv"):
    """
    Load the phishing email dataset from a CSV file.

    Parameters:
        filepath (str): Path to the CSV file

    Returns:
        pd.DataFrame: Loaded dataset
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'. "
            "Please run generate_dataset() first."
        )

    df = pd.read_csv(filepath, encoding="utf-8")
    print(f"[OK] Dataset loaded from: {filepath}")
    print(f"    Total samples: {len(df)}")
    print(f"    Columns: {list(df.columns)}")
    return df


# -------------------------------------------------------------------------
# Run this module directly to generate the dataset
# -------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("Phishing Email Dataset Generator")
    print("IICT Summer Internship Project")
    print("=" * 60)
    df = generate_dataset(num_samples=2000)
    print("\nSample entries:")
    print(df.head())
    print(f"\nLabel distribution:\n{df['label'].value_counts()}")
