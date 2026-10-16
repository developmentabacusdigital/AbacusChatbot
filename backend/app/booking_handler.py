"""
Abacus Digital Chatbot - Booking Handler
Calendly integration for qualified leads.
"""

import logging
from typing import Dict, Any

from .config import settings
from .knowledge_base import get_service_url

logger = logging.getLogger(__name__)


class BookingHandler:
    """Manages booking flow for qualified leads."""

    def __init__(self):
        self.calendly_url = settings.calendly_url

    def generate_booking_response(
        self,
        lead_data: Dict[str, Any],
        qualification_score: float,
    ) -> Dict[str, Any]:
        """
        Generate a booking response with Calendly link.

        Returns:
        {
            "message": str,
            "booking_url": str,
            "show_booking": bool,
        }
        """
        name = lead_data.get("name", "")
        pain_point = lead_data.get("pain_point", "your needs")
        service = lead_data.get("service_interest", "our services")

        greeting = f"Great talking with you{', ' + name if name else ''}!"

        message = f"""{greeting} Based on what you've shared about {pain_point}, I think a discovery call with our team would be the perfect next step.

During the call, we'll:
• Dive deeper into your specific requirements
• Discuss how {service if service != 'our services' else 'our services'} can address your challenges
• Outline a tailored approach and timeline
• Give you a clear picture of investment and next steps

**[Get in touch with the team]({self.calendly_url})**

The call is completely free, no obligations. We just want to make sure we're the right fit for you!"""

        return {
            "message": message,
            "booking_url": self.calendly_url,
            "show_booking": True,
        }

    def generate_self_serve_response(self, lead_data: Dict[str, Any]) -> str:
        """Short, in-flow handoff for a warm-but-not-ready visitor.

        Used only when the qualifier has not marked the visitor as ready to
        book after several turns. Instead of dumping a resource list, offer
        one clear next step.
        """
        return (
            "It sounds like there's a real project in there. The fastest way "
            "to get a straight answer is a short call with the team — they'll "
            "walk you through what's possible and give you a concrete next "
            "step. Want me to set that up?"
        )

# Singleton
booking_handler = BookingHandler()





