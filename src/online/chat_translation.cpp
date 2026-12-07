#include "online/chat_translation.hpp"

#include "config/user_config.hpp"
#include "online/request_manager.hpp"
#include "online/picojson.h"

namespace
{
    std::string baseURL()
    {
        std::string url = UserConfigParams::m_chat_translation_url;
        while (!url.empty() && url.back() == '/')
            url.pop_back();
        return url;
    }

    bool readJSON(const Online::HTTPRequest& request, picojson::value* value)
    {
        if (request.hadDownloadError() || request.getHTTPStatus() < 200 ||
            request.getHTTPStatus() >= 300 || request.getData().size() > 1024 * 1024)
            return false;
        return picojson::parse(*value, request.getData()).empty();
    }

    std::string field(const picojson::value& object, const std::string& name)
    {
        if (!object.is<picojson::object>() || !object.get(name).is<std::string>())
            return {};
        return object.get(name).get<std::string>();
    }
}

namespace Online
{
    bool ChatTranslationRequest::isConfigured()
    {
        if (!RequestManager::isRunning() || UserConfigParams::m_internet_status !=
            RequestManager::IPERM_ALLOWED)
            return false;
        const std::string url = baseURL();
        const bool https = StringUtils::startsWith(url, "https://");
        if ((!https && !StringUtils::startsWith(url, "http://")) ||
            url.find_first_of("@\\?#\r\n\t ") != std::string::npos)
            return false;
        const size_t start = https ? 8 : 7;
        const std::string authority = url.substr(start, url.find('/', start) - start);
        if (authority.empty())
            return false;
        const size_t port = authority.find(':', authority.front() == '[' ?
            authority.find(']') : 0);
        const std::string host = StringUtils::toLowerCase(authority.substr(0, port));
        const bool local = host == "127.0.0.1" || host == "localhost" || host == "[::1]";
        return local || (https && !(UserConfigParams::m_chat_translation_key == ""));
    }

    ChatTranslationRequest::ChatTranslationRequest(Type type, const std::string& text,
        const std::string& target) : m_type(type)
    {
        m_disable_sending_log = true;
        setURL(baseURL() + "/translate");
        if (!(UserConfigParams::m_chat_translation_key == ""))
            addParameter("api_key", std::string(UserConfigParams::m_chat_translation_key));
        addParameter("q", text);
        addParameter("source", "auto");
        addParameter("target", target);
        addParameter("format", "text");
    }

    std::string ChatTranslationRequest::targetForLocale(std::string tag)
    {
        tag = StringUtils::toLowerCase(StringUtils::findAndReplace(tag, "_", "-"));
        const std::string base = tag.substr(0, tag.find('-'));
        if (base == "zh")
            return StringUtils::startsWith(tag, "zh-hant") || tag == "zh-tw" ||
                tag == "zh-hk" || tag == "zh-mo" ? "zh-Hant" : "zh-Hans";
        if (tag == "pt-br") return "pt-BR";
        if (base == "fil") return "tl";
        return base;
    }

    bool ChatTranslationRequest::readTranslation(irr::core::stringw* text,
                                                 std::string* detected) const
    {
        picojson::value response;
        if (!readJSON(*this, &response) || !response.is<picojson::object>())
            return false;
        const std::string result = field(response, "translatedText");
        *detected = field(response.get("detectedLanguage"), "language");
        if (result.empty() || result.size() > 16384 || detected->empty() ||
            result.find('\0') != std::string::npos)
            return false;
        *text = StringUtils::utf8ToWide(result);
        text->replace(L'\n', L' ').replace(L'\r', L' ');
        return !text->empty();
    }
}
