#ifndef HEADER_CHAT_TRANSLATION_HPP
#define HEADER_CHAT_TRANSLATION_HPP

#include "online/http_request.hpp"

namespace Online
{
    class ChatTranslationRequest : public HTTPRequest
    {
    public:
        enum Type { PROBE, MESSAGE, DRAFT };
        const Type m_type;

        static bool isConfigured();
        static std::string targetForLocale(std::string tag);
        ChatTranslationRequest(Type type, const std::string& text,
                               const std::string& target);
        bool readTranslation(irr::core::stringw* text, std::string* detected) const;
    };
}
#endif
