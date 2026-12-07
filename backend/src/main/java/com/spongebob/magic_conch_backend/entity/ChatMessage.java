package com.spongebob.magic_conch_backend.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableField;
import com.baomidou.mybatisplus.annotation.TableName;
import com.fasterxml.jackson.annotation.JsonInclude;
import com.spongebob.magic_conch_backend.mapper.ChatSourcesTypeHandler;
import lombok.Data;
import java.util.Date;
import java.util.List;

@Data
@TableName(value = "chat_message", autoResultMap = true)
public class ChatMessage {

    @TableId(type = IdType.AUTO)
    private Long id;

    private Long sessionId;

    private String role;

    private String content;

    private Date createTime;

    @JsonInclude(JsonInclude.Include.NON_EMPTY)
    @TableField(value = "sources_json", typeHandler = ChatSourcesTypeHandler.class)
    private List<ChatSource> sources;
}
